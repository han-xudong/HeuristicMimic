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

#pragma once

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <mujoco/mujoco.h>
#include <vector>

namespace {
// The reference, every predictor and the verifier all use SI units.
// An error state is (35 tangent coordinates, 35 velocity differences).
// Each input is a normalized residual on the 29 joint position targets.
using namespace Eigen;
using V = VectorXd;
using M = MatrixXd;
using namespace std;
using Vec = Map<VectorXd>;
using CV = Map<const VectorXd>;
constexpr int h = 10, nu = 29;
constexpr double dt = .02, support_impedance = 5.9174, moment_gain = .9153;
constexpr double terminal_cost = 8.3361, rate_cost = .02212;
constexpr double support_return = 14.1868;
constexpr int iterations = 2;
// Only gains adjusted online cross the Python boundary. Order matches _Gain.
enum Parameter {
  p_stride, p_posture_cost,
  p_support_height, p_support_speed, p_swing_lift,
  p_orientation_cost, p_linear_cost, p_angular_cost, p_crouch,
  p_terminal_com, p_stance_foot, p_impulse
};

// With this model there is no actuator state, mocap or external wrench.
// Preserve the solver warm start when evaluating competing actions.
struct State {
  double q[36], v[35], warm[35], time;
  void save(mjData *d) {
    mju_copy(q, d->qpos, 36);
    mju_copy(v, d->qvel, 35);
    mju_copy(warm, d->qacc_warmstart, 35);
    time = d->time;
  }
  void put(mjData *d) const {
    mju_copy(d->qpos, q, 36);
    mju_copy(d->qvel, v, 35);
    mju_copy(d->qacc_warmstart, warm, 35);
    d->time = time;
  }
};
struct Balance {
  Matrix<double, 2, 70> J = Matrix<double, 2, 70>::Zero();
  Vector2d err = Vector2d::Zero();
  double w = 0;
  void add(M &P, V &g) const {
    P.noalias() += w * J.transpose() * J;
    g.noalias() += w * J.transpose() * err;
  }
};
using Jac = Matrix<double, 3, 35, RowMajor>;
struct LoadedPoint {
  Jac jac;
  Matrix3d impedance;
  double normal;
};
struct Feedback {
  V a = V::Zero(29);
  M k = M::Zero(29, 70);
};
struct Frame : Feedback {
  // The local linear model is only needed if this candidate wins. Capture
  // the load and the current Jacobians before stepping the model again.
  std::vector<LoadedPoint> load;
  int loaded = 0;
  Jac com;
  Matrix3d rotation;
  V authority = V::Ones(29);
  Balance bal, impulse;
  State x;
  // Retain the accepted rollout's tracking and landing errors for solve().
  V error = V(70), landing_error = V(8);
  V u = V::Zero(29);
  M F = M::Zero(70, 99);
  Vector3d spin = Vector3d::Zero();
  bool pending = false;
};
struct Planner {
  mjModel *m;
  mjData *d;
  const double *qs, *vs, *scale, *pars;
  const double *refq(int i) const { return qs + 36 * i; }
  const double *refv(int i) const { return vs + 35 * i; }
  V kp = V(29), kd = V(29), ku = V(29), cost = V(70), reg = V(29);
  struct Law;
  struct Contacts;
  vector<Law> &laws;
  Contacts &contacts;
  Planner(mjModel *m, mjData *d, const double *q, const double *v,
          const double *s, const double *p, vector<Law> &laws, Contacts &contacts)
      : m(m), d(d), qs(q), vs(v), scale(s), pars(p), laws(laws), contacts(contacts) {
    for (int i = 0; i < nu; i++) {
      kp[i] = m->actuator_gainprm[i * mjNGAIN];
      kd[i] = -m->actuator_biasprm[i * mjNBIAS + 2];
      ku[i] = kp[i] * scale[i];
    }
    cost << 260, 260, 520, 90, 90, 48, 8, 8, 6, 7, 4, 4, 8, 8, 6, 7, 4, 4, 12,
        18, 18, 3, 3, 2, 2, 1, 1, 1, 3, 3, 2, 2, 1, 1, 1, 5, 5, 6, 1, 1, .7,
        .075, .075, .06, .06, .03, .03, .075, .075, .06, .06, .03, .03, .1, .15,
        .15, .03, .03, .02, .02, .01, .01, .01, .03, .03, .02, .02, .01, .01,
        .01;
    cost.tail(35) *= .7781;
    cost.segment(6, 29) *= p[p_posture_cost];
    reg.setConstant(.0162);
    cost.head(2) *= .2;
    cost[2] *= 4.5;
    cost.segment(3, 3) *= p[p_orientation_cost];
    cost.segment(35, 3) *= p[p_linear_cost];
    cost.segment(38, 3) *= p[p_angular_cost];
    cost.segment(21, 14) *= .65;
    cost.tail(14) *= .65;
    // Allow yaw error before sacrificing roll and pitch stability.
    cost[5] *= .0625;
    cost[40] *= .0625;
  }
  struct Law : Feedback {
    Vector2d speed, center;
    V shift = V::Zero(35);
    double sw[2] = {};
    M foot = M::Zero(8, 70);
    V target = V::Zero(8);
    M hessian;
  };
  // The support Jacobian is shared by every contact at the same state.
  Jac com_cache;
  bool valid = false;
  const Jac &com_jac() {
    if (!valid) {
      mj_jacSubtreeCom(m, d, com_cache.data(), 1);
      valid = true;
    }
    return com_cache;
  }
  // Approximate the change in the moment of the vertical support force
  // about the center of mass when the stance foot moves relative to it.
  static void support_moment(M &K, const Jac &j, double z, const Matrix3d &rotation,
                             const Jac &com) {
    Matrix3d skew = Matrix3d::Zero();
    skew(0, 1) = z;
    skew(1, 0) = -z;
    K.block(3, 0, 3, 35).noalias() +=
        dt * moment_gain * rotation.transpose() * skew * (j - com);
  }
  struct Foot {
    Vector3d center = Vector3d::Zero();
    double z = 3.;
    int body;
  };
  Foot foot(int side) const {
    const int first = side ? 16 : 7;
    Foot f;
    f.body = m->geom_bodyid[first];
    for (int i = first; i < first + 4; ++i) {
      f.center += .25 * Map<Vector3d>(d->geom_xpos + 3 * i);
      f.z = min(f.z, d->geom_xpos[3 * i + 2]);
    }
    return f;
  }
  // Penalize extrapolated COM drift in slow single support. A flight,
  // double support or roll on the ground has no unique stance foot.
  Balance balance() {
    Balance bal;
    if (d->qpos[2] < .54)
      return bal;
    const Jac &com = com_jac();
    Vector2d vel = (com * Vec(d->qvel, 35)).head<2>();
    if (vel.norm() > .65)
      return bal;
    const Foot left = foot(0), right = foot(1);
    if ((left.z <= .045) == (right.z <= .045))
      return bal;
    const Foot &stance = left.z <= .045 ? left : right;
    const auto &mid = stance.center;
    Jac j;
    mj_jac(m, d, j.data(), nullptr, mid.data(), stance.body);
    bal.w = 1200. * exp(-9 * vel.squaredNorm());
    bal.err = Map<Vector2d>(d->subtree_com + 3) - mid.head<2>() +
              .27 * vel;
    bal.J.leftCols(35) = (com - j).topRows(2);
    bal.J.rightCols(35) = .27 * com.topRows(2);
    return bal;
  }

  // Penalize foot placement relative to the moving COM, not a fixed
  // world point. A forward velocity error asks for a farther footfall.
  // The last two rows penalize COM drift over a quarter-second preview.
  void landing(Law &law) {
    const Jac &com = com_jac();
    const double w = sqrt(130.), height = sqrt(910.), drift = sqrt(80.);
    for (int k = 0; k < 2; ++k) {
      const auto f = foot(k);
      double z = f.z - .005;
      Jac j;
      mj_jac(m, d, j.data(), nullptr, f.center.data(), f.body);
      const int u = 3 * k;
      law.foot.block(u, 0, 2, 35) = w * (j - com).topRows(2);
      law.foot.block(u, 35, 2, 35) = (-.2 * w) * com.topRows(2);
      law.foot.block(u + 2, 0, 1, 35) = height * j.row(2);
      // Lift by the missing clearance, including fast horizontal toe-off.
      double speed = (j * Vec(d->qvel, 35)).head<2>().norm();
      double moving = clamp((speed - .42) * .85, 0., 1.);
      double deficit = .052 * max(law.sw[k], moving) - max(0., z - .005);
      law.target[u + 2] = height * (max(0., deficit) - .35 * clamp(z, 0., .012));
    }
    law.foot.block(6, 0, 2, 35) = drift * com.topRows(2);
    law.foot.block(6, 35, 2, 35) = drift * .25 * com.topRows(2);
    law.hessian = law.foot.transpose() * law.foot;
  }

  Balance dynamics(int t, M &F, Law &law) {
    // Linearize velocity and position error over an entire control step.
    auto q = refq(t), v = refv(t), q1 = refq(t + 1), v1 = refv(t + 1);
    mju_copy(d->qpos, q, 36);
    mju_copy(d->qvel, v, 35);
    valid = false;
    // Nominal linearization uses rigid kinematics, mass and bias only.
    mj_fwdKinematics(m, d);
    mj_makeM(m, d);
    mj_comVel(m, d);
    mj_rne(m, d, 0, d->qfrc_bias);
    M mass(35, 35);
    mj_fullM(m, d, mass.data());
    M A = mass, K = M::Zero(35, 35);
    A.diagonal().tail(29) += dt * (kd + .6 * dt * kp);
    K.diagonal().tail(29) = -dt * kp;
    V vel = CV(v, 35), next = CV(v1, 35);
    V diff(35);
    mj_differentiatePos(m, diff.data(), 1, q, q1);
    V drift = .5 * dt * (vel + next) - diff;
    V b0 = mass * (vel - next) - dt * Vec(d->qfrc_bias, 35);
    b0.tail(29).array() +=
        dt *
        (kp.array() * (diff.tail(29).array() - .009 * vel.tail(29).array()) -
         kd.array() *
             (.45 * vel.tail(29).array() + .55 * next.tail(29).array()));
    Jac mean = Jac::Zero();
    double sum = 0;
    for (int i = 1; i < m->ngeom; i++) {
      bool foot = m->geom_type[i] == mjGEOM_SPHERE;
      // The origin-aligned ground plane is below the entire bounding
      // sphere. The exact distance cannot pass the 82 mm cutoff.
      if (d->geom_xpos[3 * i + 2] - m->geom_rbound[i] > .083)
        continue;
      if (!foot && q[2] > .62)
        continue;
      double xyz[6];
      double z = mj_geomDistance(m, d, i, 0, .1, xyz);
      if (z > .082)
        continue;
      int b = m->geom_bodyid[i];
      Jac j;
      mj_jac(m, d, j.data(), nullptr, xyz, b);
      Vector3d u = j * vel;
      if (foot) {
        int side = (i >= 16);
        law.sw[side] =
            max(law.sw[side], clamp((u.head<2>().norm() - .28) * 1.5, 0., 1.) *
                                  clamp((.075 - z) * 25., 0., 1.));
      }
      double w = support_impedance *
          exp(-max(0., z - .012) * pars[p_support_height] -
              u.head<2>().squaredNorm() * pars[p_support_speed] -
              max(0., u[2]) * 5.);
      if (!foot && q[2] < .55) {
        // A sliding forearm or knee can still carry normal load.
        // Keep the tangential model and add only the missing vertical term.
        const double support = support_impedance *
            exp(-max(0., z - .01) * 55. - u.head<2>().squaredNorm() * .45 -
                max(0., u[2]) * 4.);
        const double normal = max(0., support - w);
        mean += normal * j;
        sum += normal;
        A.noalias() += normal * j.row(2).transpose() * j.row(2);
        K.noalias() -= normal * support_return *
                       j.row(2).transpose() * j.row(2);
        b0.noalias() -= normal * (u[2] + support_return * (z + .002)) *
                        j.row(2).transpose();
      }
      if (w < .001)
        continue;
      mean += w * j;
      sum += w;
      A.noalias() += w * j.transpose() * j;
      K.noalias() -=
          w * support_return * j.row(2).transpose() * j.row(2);
      u[2] += support_return * (z + .002);
      b0.noalias() -= w * j.transpose() * u;
    }
    // Implicit support impulse opposing the next horizontal
    // momentum error per unit mass, Jcom * delta_v_next.
    const auto J = com_jac().topRows(2);
    A.noalias() += (pars[p_impulse] * sum) * J.transpose() * J;
    if (sum > 1)
      support_moment(K, mean / sum, 9.81 * m->body_subtreemass[1],
                     Map<const Matrix<double, 3, 3, RowMajor>>(d->xmat + 9), com_jac());
    M b = M::Zero(35, 100);
    b.leftCols(35) = K;
    b.middleCols(35, 35) = mass;
    b.block(6, 70, 29, 29).diagonal() = dt * ku;
    b.col(99) = b0;
    F.resize(70, 100);
    F.bottomRows(35) = A.llt().solve(b);
    F.topRows(35) = .6 * dt * F.bottomRows(35);
    F.topLeftCorner(35, 35).diagonal().array() += 1;
    F.block(0, 35, 35, 35).diagonal().array() += .4 * dt;
    F.col(99).head(35) += drift;
    for (int k = 0; k < 2; k++) {
      double l = law.sw[k] * pars[p_swing_lift];
      law.shift[6 + 6 * k] = -l * .5;
      law.shift[9 + 6 * k] = l;
      law.shift[10 + 6 * k] = -.65 * l;
    }
    law.speed = com_jac().topRows(2) * vel;
    law.center = Map<Vector2d>(d->subtree_com + 3);
    landing(law);
    return balance();
  }
  // Both the reference sweep and the iLQR passes eliminate the same
  // 29-dimensional control block of the local quadratic objective.
  void eliminate(M &P, V &g, const M &Q, const V &l, Feedback &fb, bool first) {
    auto solver = Q.bottomRightCorner(29, 29).llt();
    fb.k = -solver.solve(Q.bottomLeftCorner(29, 70));
    fb.a = -solver.solve(l.tail(29));
    if (first)
      return;
    P = Q.topLeftCorner(70, 70);
    P.noalias() += Q.topRightCorner(70, 29) * fb.k;
    g = l.head(70);
    g.noalias() += Q.topRightCorner(70, 29) * fb.a;
  }
  void riccati(M &P, V &g, Law &law, M &F, const Balance &bal, bool first) {
    P += law.hessian;
    g.noalias() -= law.foot.transpose() * law.target;
    bal.add(P, g);
    P.diagonal() += cost;
    g.head(35) -= cost.head(35).cwiseProduct(law.shift);
    g[2] += cost[2] * pars[p_crouch];
    g.noalias() += P * F.col(99);
    M PN = P * F.leftCols(99);
    M Q = F.leftCols(99).transpose() * PN;
    V l = F.leftCols(99).transpose() * g;
    Q.diagonal().tail(29).array() += .18;
    eliminate(P, g, Q, l, law, first);
    if (first)
      return;
    P *= .99;
    g *= .99;
  }
  V reflex(int i, const State &x) {
    V e = diff(x, i);
    return (laws[i].a + 1.0578 * laws[i].k * e).cwiseMin(4.8).cwiseMax(-4.8);
  }
  // For the second sweep, use contacts from the actual candidate and
  // linearize one 20 ms interval with a compliant support approximation.
  struct ContactSample {
    int count = 0;
    double normal = 0.;
    Vector3d point_sum = Vector3d::Zero();
    Matrix3d impedance = Matrix3d::Zero();
  };
  // Storage lives in the one solver workspace, reused across rollouts.
  struct Contacts {
    vector<ContactSample> samples;
    VectorXd authority = VectorXd::Ones(nu);
    int used = 0;
    void clear(int ngeom) {
      if (samples.size() < size_t(ngeom))
        samples.resize(ngeom);
      fill_n(samples.begin(), used, ContactSample{});
      used = 0;
      authority.setOnes();
    }
  };
  // Collect the load over all four 5 ms steps. Using just the last
  // contact misses toe-off and treats late impacts as sustained support.
  void sample_contacts() {
    for (int i = 0; i < d->ncon; ++i) {
      const auto &c = d->contact[i];
      if (c.efc_address < 0 || c.dim != 3)
        continue;
      // Only robot-to-floor pairs are enabled. The plane is geom 0.
      if (c.geom[0] != 0 && c.geom[1] != 0)
        continue;
      const int id = c.geom[0] + c.geom[1];
      auto &sample = contacts.samples[id];
      double force[6];
      mj_contactForce(m, d, i, force);
      sample.normal += .25 * force[0];
      sample.count++;
      sample.point_sum += Map<const Vector3d>(c.pos);
      contacts.used = max(contacts.used, id + 1);
      // Three-dimensional pyramidal contacts have two pairs of edges.
      // Only loaded directions resist further motion. Fade out near zero
      // force so that a grazing edge cannot pin the foot to the floor.
      const auto basis = Map<const Matrix<double, 3, 3, RowMajor>>(c.frame);
      for (int r = 0; r < 4; ++r) {
        const int idx = c.efc_address + r;
        if (d->efc_force[idx] <= 0.)
          continue;
        const int axis = r / 2 + 1;
        Vector3d dir = basis.row(0).transpose() +
                       ((r & 1) ? -1. : 1.) * c.friction[axis - 1] *
                           basis.row(axis).transpose();
        const double weight =
            .25 * d->efc_D[idx] * min(1., d->efc_force[idx] / 3.);
        sample.impedance.noalias() += weight * dir * dir.transpose();
      }
    }
    // A clipped actuator has little incremental authority during that
    // fraction of the tick. This changes derivatives only, never torques.
    for (int i = 0; i < nu; ++i)
      if (abs(d->actuator_force[i]) >= m->actuator_forcerange[2*i+1] - 1e-5)
        contacts.authority[i] -= .25 * .95;
  }
  void capture(Frame &f) {
    // Store inertia in the unused columns of F.
    mj_fullM(m, d, f.F.data() + 70 * 70);
    f.spin = .02 * .5 * Vec(d->qvel + 3, 3);
    f.authority = contacts.authority;
    f.loaded = 0;
    for (int i = 1; i < contacts.used; ++i) {
      const auto &hit = contacts.samples[i];
      if (!hit.count)
        continue;
      if (int(f.load.size()) <= f.loaded)
        f.load.emplace_back();
      auto &out = f.load[f.loaded++];
      const Vector3d point = hit.point_sum / hit.count;
      mj_jac(m, d, out.jac.data(), nullptr, point.data(), m->geom_bodyid[i]);
      out.normal = min(900., hit.normal);
      out.impedance = hit.impedance;
    }
    if (f.loaded) {
      f.com = com_jac();
      f.rotation = Map<const Matrix<double, 3, 3, RowMajor>>(d->xmat + 9);
    }
    f.pending = true;
  }
  // Only accepted rollouts need derivatives. Reuse them if a line search
  // does not improve the incumbent trajectory.
  void finish_linearization(Frame &f) {
    auto A = f.F.bottomLeftCorner(35, 35);
    auto b = f.F.topRows(35);
    A = Map<const M>(f.F.data() + 70 * 70, 35, 35);
    b.middleCols(35, 35) = A;
    b.rightCols(29).setZero();
    M K = M::Zero(35, 35);
    const auto &control = f.authority;
    A.diagonal().tail(29) += dt * (kd + .65 * dt * kp).cwiseProduct(control);
    K.diagonal().tail(29) = -dt * kp.cwiseProduct(control);
    for (int i = 0; i < f.loaded; ++i) {
      const auto &hit = f.load[i];
      const Jac &j = hit.jac;
      support_moment(K, j, hit.normal, f.rotation, f.com);
      A.noalias() += j.transpose() * hit.impedance * j;
      K.noalias() -= 31.7479 * j.transpose() *
                     (.7 * hit.impedance.col(2)) * j.row(2);
    }
    b.leftCols(35) = K;
    b.rightCols(29).bottomRows(29).diagonal() = dt * ku.cwiseProduct(control);
    f.pending = false;
    auto solver = f.F.bottomLeftCorner(35, 35).llt();
    f.F.bottomRows(35) = solver.solve(f.F.topRows(35));
    f.F.topRows(35) = .6 * dt * f.F.bottomRows(35);
    f.F.block(0, 35, 35, 35).diagonal().array() += .4 * dt;
    f.F.topLeftCorner(35, 35).diagonal().array() += 1;
    // Transport small orientation errors into the rotating body frame.
    const Vector3d &w = f.spin;
    Matrix3d r;
    r << 0., w[2], -w[1], -w[2], 0., w[0], w[1], -w[0], 0.;
    f.F.block(3, 3, 3, 3) += r;
  }
  // Keep multiplication separate from addition for bitwise agreement
  // with NumPy. Even a one-bit change can move a subsequent impact.
  double step(int t, const V &u, bool linear) {
    valid = false;
    for (int i = 0; i < nu; i++) {
      volatile double off = scale[i] * u[i];
      d->ctrl[i] = refq(t + 1)[7 + i] + off;
    }
    if (linear)
      contacts.clear(m->ngeom);
    // Sum the four ground reactions on the floating base.
    double impulse = 0.;
    for (int k = 0; k < 4; ++k) {
      mj_step(m, d);
      impulse += d->qfrc_constraint[2];
      if (linear)
        sample_contacts();
    }
    return impulse * (.25 / (9.81 * m->body_subtreemass[1]));
  }
  V diff(const State &x, int t) {
    V e(70);
    mj_differentiatePos(m, e.data(), 1, refq(t), x.q);
    e.tail(35) = CV(x.v, 35) - CV(refv(t), 35);
    return e;
  }
  V delta(const State &x) {
    V e(70);
    mj_differentiatePos(m, e.data(), 1, x.q, d->qpos);
    e.tail(35) = Vec(d->qvel, 35) - CV(x.v, 35);
    return e;
  }
  V last = V::Zero(29);
  // Compare proposals by integrating the actual model for four substeps
  // per sample. No approximated state is ever passed to the evaluator.
  double rollout(vector<Frame> &frames, const vector<Frame> *prev,
                 double alpha, bool linear, double limit, int shifted = 0) {
    frames[0].x.put(d);
    double obj = 0;
    for (int i = 0; i < h; i++) {
      Frame &f = frames[i];
      if (prev) {
        const auto &old = (*prev)[i];
        f.u = old.u + (alpha * old.a + old.k * delta(old.x))
                          .cwiseMin(2.)
                          .cwiseMax(-2.);
        f.u = f.u.cwiseMin(5.5).cwiseMax(-5.5);
      } else if (i >= shifted)
        f.u = reflex(i, f.x);
      const double load = step(i, f.u, linear);
      if (linear)
        capture(f);
      State &x = frames[i + 1].x;
      x.save(d);
      V &e = f.error;
      e = diff(x, i + 1);
      f.landing_error = laws[i + 1].foot * e - laws[i + 1].target;
      double extra = f.landing_error.squaredNorm();
      e.head(35) -= laws[i + 1].shift;
      e[2] += pars[p_crouch];
      double l = extra +
                 cost.dot(e.cwiseProduct(e)) *
                     (i == h - 1 ? terminal_cost : 1) +
                 reg.dot(f.u.cwiseProduct(f.u));
      f.bal = balance();
      l += f.bal.w * f.bal.err.squaredNorm();
      // Post-contact momentum per unit mass plus a restoring speed.
      // Freeze the impulse and COM Jacobian in each backward pass.
      auto &b = f.impulse;
      mj_fwdKinematics(m, d);
      valid = false;
      const auto J = com_jac().topRows(2);
      b.w = (20. * pars[p_impulse]) * load;
      b.err = J * CV(x.v, 35) - laws[i + 1].speed
            + 2. * (Map<Vector2d>(d->subtree_com + 3) - laws[i + 1].center);
      b.J.leftCols(35) = 2. * J;
      b.J.rightCols(35) = J;
      l += b.w * b.err.squaredNorm();
      l += rate_cost * (f.u - (i ? frames[i - 1].u : last)).squaredNorm();
      obj += l;
      // All stage costs are nonnegative. Ties retain the incumbent.
      if (obj >= limit)
        return obj;
    }
    return obj;
  }
  // Dynamic programming on local deviations gives a feedforward step
  // and a feedback matrix for each point on the current rollout.
  void solve(vector<Frame> &F, double damp) {
    M P = M::Zero(70, 70);
    V g = V::Zero(70);
    for (int i = h - 1; i >= 0; i--) {
      auto &f = F[i];
      V w = cost * (i == h - 1 ? terminal_cost : 1.);
      f.bal.add(P, g);
      f.impulse.add(P, g);
      P.diagonal() += w;
      const Law &law = laws[i + 1];
      P += law.hessian;
      g.noalias() += law.foot.transpose() * f.landing_error;
      g += w.cwiseProduct(f.error);
      if (f.pending)
        finish_linearization(f);
      M PN = P * f.F.leftCols(99);
      M Q = f.F.leftCols(99).transpose() * PN;
      V l = f.F.transpose() * g;
      Q.diagonal().tail(29).array() += reg.array() + damp;
      l.tail(29) += reg.cwiseProduct(f.u);
      Q.diagonal().tail(29).array() += 2 * rate_cost;
      l.tail(29) += rate_cost * (2 * f.u - (i ? F[i - 1].u : last) -
                                 (i + 1 < h ? F[i + 1].u : f.u));
      eliminate(P, g, Q, l, f, i == 0);
    }
  }
};
} // namespace
