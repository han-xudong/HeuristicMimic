// ----------------------------------------------------------------------------
// Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// ----------------------------------------------------------------------------

#include "mpc.hpp"
// Reuse the previous horizon after shifting it by one stride. Compare it
// with a fresh analytic feedback rollout and refine the cheaper trajectory.
// All reads are confined to frames 0 through h in the supplied window.
namespace {

// A single solver retains the buffers for mutually exclusive line search
// candidates. No secondary thread or environment is involved.
struct Workspace {
  vector<Frame> f, r;
  vector<Planner::Law> laws;
  M stage;
  Planner::Contacts contacts;
  Workspace() : f(h + 1), r(h + 1), laws(h + 1) {}
};
struct Horizon : Planner {
  using Planner::Planner;

  void end_cost(Law &law, int t) {
    mju_copy(d->qpos, refq(t), 36);
    mju_copy(d->qvel, refv(t), 35);
    valid = false;
    mj_fwdKinematics(m, d);
    Jac com = com_jac();
    law.speed = com.topRows(2) * CV(refv(t), 35);
    law.center = Map<Vector2d>(d->subtree_com + 3);
    double z = d->subtree_com[5];
    double w = sqrt(pars[p_terminal_com]) * clamp((z - .38) * 4., 0., 1.);
    Jac J;
    mj_angmomMat(m, d, J.data(), 1);
    law.target.setZero();
    // Project COM velocity and trunk angular momentum 250 ms ahead.
    auto project = [&](int row, double weight) {
      const double a = weight * .25;
      const double b = a / (m->body_subtreemass[1] * max(.4, z));
      law.foot.block(row, 35, 2, 35) = a * com.topRows(2);
      law.foot.block(row, 35, 1, 35) += b * J.row(1);
      law.foot.block(row + 1, 35, 1, 35) -= b * J.row(0);
    };
    law.foot.block(0, 0, 2, 35) = w * com.topRows(2);
    project(0, w);
    const Foot feet[] = {foot(0), foot(1)};
    for (int k = 0; k < 2; ++k) {
      const int row = 2 + 2 * k;
      const auto &mid = feet[k].center;
      Jac j;
      mj_jac(m, d, j.data(), nullptr, mid.data(), feet[k].body);
      // A high, rising foot contributes little to immediate balance.
      // Restore its weight as it approaches the plane and include trunk
      // momentum in the projected COM relative to each potential contact.
      const double vz = (j * Vec(d->qvel, 35))[2];
      const double weight =
          w * 1.2 * clamp(1.35 - 6. * mid[2] - .24 * vz, .25, 1.0);
      law.foot.block(row, 0, 2, 35) = weight * (com - j).topRows(2);
      project(row, weight);
      // Bias the extrapolated COM toward a lone stance foot outside a 55 mm dead band.
      if (pars[p_stance_foot] <= 0 || weight <= 0.)
        continue;
      double z1 = feet[k].z - .005, z2 = feet[1 - k].z - .005;
      const double support =
          clamp((.055 - z1) * 25, 0., 1.) * clamp((z2 - .2) * 4., 0., 1.);
      Vector2d cap = Map<Vector2d>(d->subtree_com + 3) - mid.head<2>();
      cap += (law.foot.block(row, 35, 2, 35) * Vec(d->qvel, 35)) / weight;
      const double length = cap.norm();
      cap *= pars[p_stance_foot] * support * clamp(length - .055, 0., .15)
             / max(.055, length);
      law.target.segment(row, 2) = -weight * cap;
    }
    // Penalize projected COM height error and vertical speed separately.
    // A low, fast descent must already be braked before the horizon ends.
    const double lift = sqrt(2500.);
    law.foot.block(6, 0, 1, 35) = lift * com.row(2);
    law.foot.block(6, 35, 1, 35) = (.12 * lift) * com.row(2);
    law.foot.block(7, 35, 1, 35) = (.09 * lift) * com.row(2);
    law.hessian = law.foot.transpose() * law.foot;
  }
  void prepare(Workspace &pool) {
    end_cost(laws[h], h);
    M P = laws[h].hessian;
    V g = V::Zero(70);
    g.noalias() -= laws[h].foot.transpose() * laws[h].target;
    for (int j = h - 1; j >= 0; --j) {
      laws[j].sw[0] = laws[j].sw[1] = 0;
      auto bal = dynamics(j, pool.stage, laws[j]);
      riccati(P, g, laws[j], pool.stage, bal, j == 0);
    }
  }
  double run(double *initial, double *warm, double *states,
             double *gains, int first, Workspace &pool) {
    auto &f = pool.f;
    auto &r = pool.r;
    prepare(pool);
    int stride = int(pars[p_stride]);
    State x;
    static_assert(sizeof(State) == 107 * sizeof(double));
    memcpy(&x, initial, sizeof x);
    f[0].x = x;
    if (!first)
      last = CV(warm + 29 * (stride - 1), 29);
    const int shifted = first ? 0 : h - stride;
    for (int i = 0; i < shifted; i++)
      f[i].u = CV(warm + 29 * (stride + i), 29);

    // Evaluate the warm proposal first. Nonnegative stage costs let
    // us abandon a competing rollout once it cannot improve the result.
    double obj = rollout(f, nullptr, 0., true, numeric_limits<double>::infinity(),
                         shifted);
    if (!first) {
      r[0].x = x;
      double t = rollout(r, nullptr, 0., true, obj);
      if (t < obj) {
        obj = t;
        r.swap(f);
      }
    }
    double damp = .0418;
    constexpr double step_size = .9918;
    for (int i = 0; i < iterations; ++i) {
      solve(f, damp);
      r[0].x = x;
      const bool linear = i + 1 < iterations;
      double t = rollout(r, &f, step_size, linear, obj);
      if (t >= obj)
        t = rollout(r, &f, .33 * step_size, linear, obj);
      if (t < obj) {
        obj = t;
        r.swap(f);
        damp *= .7;
      } else
        damp *= 5.;
    }
    for (int i = 0; i < h; i++)
      copy_n(f[i].u.data(), 29, warm + 29 * i);
    // Only the second tick may reuse feedback. The last predicted height
    // drives the next landing correction.
    copy_n(f[1].x.q, 36, states);
    copy_n(f[1].x.v, 35, states + 36);
    states[71] = f[h].x.q[2];
    Map<Matrix<double, 29, 70, RowMajor>>{gains} = laws[1].k;
    return obj;
  }
};
} // namespace
extern "C" double optimize_window(mjModel *m, mjData *d, double *q, double *v,
                                  double *s, double *g, double *x, double *prev,
                                  double *states, double *gains, int first) {
  if (g[p_stride] != 1 && g[p_stride] != 2)
    return std::numeric_limits<double>::infinity();
  static thread_local Workspace pool;
  Horizon l(m, d, q, v, s, g, pool.laws, pool.contacts);
  return l.run(x, prev, states, gains, first, pool);
}
