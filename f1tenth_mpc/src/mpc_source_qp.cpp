#include "mpc_source_qp.hpp"
#include "mpc_cycle.h"

#include <Eigen/Cholesky>
#include <algorithm>
#include <cmath>

namespace sdu_apex::source_sqp {
namespace {
using V = Eigen::VectorXd;
using M = Eigen::MatrixXd;

template<class Derived>
double inf(const Eigen::MatrixBase<Derived> &v)
{
    return v.size() ? v.template lpNorm<Eigen::Infinity>() : 0.;
}

// Largest alpha <= 1 keeping s + alpha*ds >= (1 - safety) * s.
double boundary_step(const V &s, const V &ds, double safety)
{
    double alpha = 1.;
    for (Eigen::Index i = 0; i < s.size(); ++i)
        if (ds(i) < 0.) alpha = std::min(alpha, -safety * s(i) / ds(i));
    return alpha;
}

// Every inequality block of the primal-dual iterate: slack s and multiplier l.
struct Block {
    V s, l;
    Block() = default;
    explicit Block(const V &slack) : s(slack), l(V::Ones(slack.size())) {}
    double products() const { return s.size() ? s.cwiseProduct(l).sum() : 0.; }
};
} // namespace

bool solve_convex_qp(const ConvexQp &p, int maximum_iterations, double tolerance,
                     ConvexQpResult *out, double absolute_deadline_monotonic_us)
{
    if (!out) return false;
    *out = {};
    const int n = static_cast<int>(p.gradient.size());
    const int mh = static_cast<int>(p.hard_margin.size());
    const int me = static_cast<int>(p.elastic_margin.size());
    if (n < 1 || maximum_iterations < 1 || !(tolerance > 0.) ||
        !std::isfinite(tolerance) || p.hessian.rows() != n || p.hessian.cols() != n ||
        p.lower.size() != n || p.upper.size() != n || p.hard_jacobian.rows() != mh ||
        (mh && p.hard_jacobian.cols() != n) || p.elastic_jacobian.rows() != me ||
        (me && p.elastic_jacobian.cols() != n) || p.elastic_weight.size() != me ||
        p.elastic_linear_cost.size() != me || !p.hessian.allFinite() ||
        !p.gradient.allFinite() || !p.lower.allFinite() || !p.upper.allFinite() ||
        !p.hard_jacobian.allFinite() || !p.hard_margin.allFinite() ||
        !p.elastic_jacobian.allFinite() || !p.elastic_margin.allFinite() ||
        !p.elastic_weight.allFinite() || !p.elastic_linear_cost.allFinite() ||
        (me && (p.elastic_weight.minCoeff() < 0. || p.elastic_linear_cost.minCoeff() < 0.)) ||
        (p.upper - p.lower).minCoeff() < 0.)
        return false;

    // Scaling changes neither the minimizer nor the physical multipliers.
    const double objective_scale = std::max(
        {1., inf(p.gradient), p.hessian.diagonal().cwiseAbs().maxCoeff(),
         inf(p.elastic_weight), inf(p.elastic_linear_cost)});
    const M H = p.hessian / objective_scale;
    const V g = p.gradient / objective_scale;
    const V w = p.elastic_weight / objective_scale;
    const V c = p.elastic_linear_cost / objective_scale;
    Eigen::MatrixXd A = p.hard_jacobian;
    V b = p.hard_margin;
    V hard_scale(mh);
    for (int i = 0; i < mh; ++i) {
        const double scale = 1. / std::max({1.e-3, A.row(i).norm(), std::abs(b(i))});
        hard_scale(i) = scale;
        A.row(i) *= scale;
        b(i) *= scale;
    }
    const Eigen::MatrixXd &C = p.elastic_jacobian;
    const V &d = p.elastic_margin;
    // A zero-width interval has no interior; give it a hair of width.
    V lo = p.lower, hi = p.upper;
    for (int j = 0; j < n; ++j)
        if (hi(j) - lo(j) < 1.e-9) {
            lo(j) -= 5.e-10;
            hi(j) += 5.e-10;
        }

    V x(n);
    for (int j = 0; j < n; ++j) {
        const double margin = std::min(.1, .25 * (hi(j) - lo(j)));
        x(j) = std::clamp(0., lo(j) + margin, hi(j) - margin);
    }
    const double interior = .25 * std::clamp((hi - lo).maxCoeff(), 1.e-9, 1.);
    const V elastic_at_start = C * x + d;
    V t = (-elastic_at_start).cwiseMax(0.);
    t.array() += interior;
    Block hard(V(b + A * x).cwiseMax(interior)), below(x - lo), above(hi - x),
        row((elastic_at_start + t).cwiseMax(interior)), sign(t);
    const int count = mh + 2 * n + 2 * me;

    // The maximum elastic epigraph is a property of the original command
    // box, not the Newton iterate. Calculate it once for all certificates.
    V maximum_t(me);
    for (int i = 0; i < me; ++i) {
        double minimum = d(i);
        for (int j = 0; j < n; ++j)
            minimum += C(i,j) * (C(i,j) >= 0. ? p.lower(j) : p.upper(j));
        maximum_t(i) = std::max(0., -minimum);
    }

    const auto certify = [&]() {
        const V rx = H * x + g - (mh ? V(A.transpose() * hard.l) : V::Zero(n)) -
            below.l + above.l - (me ? V(C.transpose() * row.l) : V::Zero(n));
        const V rt = w.cwiseProduct(t) + c - row.l - sign.l;
        out->dual_residual = std::max(inf(rx), inf(rt)) * objective_scale;
        out->primal_residual = std::max({
            mh ? inf(V((A * x + b - hard.s).cwiseQuotient(hard_scale))) : 0.,
            inf(V(x - lo - below.s)), inf(V(hi - x - above.s)),
            inf(V(C * x + d + t - row.s)), inf(V(t - sign.s)),
            (p.lower - x).maxCoeff(), (x - p.upper).maxCoeff(),
            mh ? -(p.hard_jacobian * x + p.hard_margin).minCoeff() : 0.});
        out->complementarity_residual = 0.;
        out->duality_gap = 0.;
        for (const Block *block : {&hard, &below, &above, &row, &sign}) {
            const V product = block->s.cwiseProduct(block->l);
            out->complementarity_residual = std::max(out->complementarity_residual,
                                                     inf(product) * objective_scale);
            out->duality_gap += product.sum() * objective_scale;
        }
        // Convexity: f(z)-f(z*) <= lambda'g(z) + e'(z-z*).
        // Bound the last term over the command box and minimal epigraphs.
        const V distance = (x - p.lower).cwiseAbs().cwiseMax((p.upper - x).cwiseAbs());
        const V t_distance = t.cwiseAbs().cwiseMax((maximum_t - t).cwiseAbs());
        const double gap = (mh ? hard.l.dot(A*x+b) : 0.) + below.l.dot(x-p.lower) +
            above.l.dot(p.upper-x) + row.l.dot(C*x+d+t) + sign.l.dot(t);
        out->objective_error_bound = std::max(0., (gap + rx.cwiseAbs().dot(distance) +
                                                  rt.cwiseAbs().dot(t_distance)) * objective_scale);
        return out->primal_residual <= 1.e-8 && out->dual_residual <= tolerance &&
               out->complementarity_residual <= tolerance;
    };

    M normal(n, n), weighted(mh + me, n);
    V Ax(mh), Cx(me), Ah(n), Cr(n), rx(n), rt(me);
    V ph(mh), pl(n), pu(n), pr(me), pt(me);
    V Dh(mh), Dl(n), Du(n), Dr(me), Dt(me), T(me), kappa(me), equilibration(n);
    V qh(mh), ql(n), qu(n), qr(me), qt(me), qh_s(mh), qr_s(me);
    V rhs(n), rhs_t(me), Cdx(me), Adx(mh);
    struct Direction {
        Direction(int n, int mh, int me)
            : x(n), t(me), sh(mh), sl(n), su(n), sr(me), st(me),
              lh(mh), ll(n), lu(n), lr(me), lt(me) {}
        V x, t, sh, sl, su, sr, st, lh, ll, lu, lr, lt;
    };
    Direction affine(n, mh, me), step(n, mh, me);
    Ah.setZero();
    Cr.setZero();
    for (int iteration = 0; iteration < maximum_iterations; ++iteration) {
        if (absolute_deadline_monotonic_us > 0. &&
            mpc_cycle_monotonic_time_us() >= absolute_deadline_monotonic_us) {
            out->deadline_exceeded = true;
            break;
        }
        out->iterations = iteration + 1;
        if (mh) {
            Ax.noalias() = A * x;
            Ah.noalias() = A.transpose() * hard.l;
        }
        if (me) {
            Cx.noalias() = C * x;
            Cr.noalias() = C.transpose() * row.l;
        }
        rx.noalias() = H * x;
        rx = rx + g - Ah - below.l + above.l - Cr;
        rt = w.cwiseProduct(t) + c - row.l - sign.l;
        ph = Ax + b - hard.s;
        pl = x - lo - below.s;
        pu = hi - x - above.s;
        pr = Cx + d + t - row.s;
        pt = t - sign.s;
        double total = hard.products();
        total += below.products() + above.products() + row.products() + sign.products();
        const double mu = total / count;
        const double complementarity =
            std::max({inf(hard.s.cwiseProduct(hard.l)), inf(below.s.cwiseProduct(below.l)),
                      inf(above.s.cwiseProduct(above.l)), inf(row.s.cwiseProduct(row.l)),
                      inf(sign.s.cwiseProduct(sign.l))}) * objective_scale;
        const double primal = std::max({inf(ph), inf(pl), inf(pu), inf(pr), inf(pt)});
        if (inf(rx) * objective_scale <= tolerance && inf(rt) * objective_scale <= tolerance &&
            complementarity <= tolerance && primal <= 1.e-8) {
            if (certify()) {
                out->converged = true;
                break;
            }
        }

        Dh = hard.l.cwiseQuotient(hard.s);
        Dl = below.l.cwiseQuotient(below.s);
        Du = above.l.cwiseQuotient(above.s);
        Dr = row.l.cwiseQuotient(row.s);
        Dt = sign.l.cwiseQuotient(sign.s);
        T = w + Dr + Dt;
        kappa = Dr.cwiseProduct(w + Dt).cwiseQuotient(T);
        normal.triangularView<Eigen::Lower>() = H;
        normal.diagonal() += Dl + Du;
        if (mh + me) {
            if (mh) weighted.topRows(mh) = Dh.cwiseSqrt().asDiagonal() * A;
            if (me) weighted.bottomRows(me) = kappa.cwiseSqrt().asDiagonal() * C;
            normal.selfadjointView<Eigen::Lower>().rankUpdate(weighted.transpose());
        }
        // Symmetric equilibration protects nearly parallel active rows.
        equilibration = normal.diagonal().cwiseMax(1.e-300).cwiseSqrt().cwiseInverse();
        for (int j = 0; j < n; ++j)
            normal.col(j).tail(n - j).array() *=
                equilibration.tail(n - j).array() * equilibration(j);
        Eigen::LLT<Eigen::Ref<M>> factor(normal);
        if (factor.info() != Eigen::Success) break;
        const auto newton = [&](double target, const Direction *cross, Direction &dir) {
            const auto q = [&](const Block &blk, const V &residual, const V &cs,
                               const V &cl, V &r) {
                r = V::Constant(blk.s.size(), target) - blk.s.cwiseProduct(blk.l) -
                    blk.l.cwiseProduct(residual);
                if (cross) r -= cs.cwiseProduct(cl);
            };
            const auto &other = cross ? *cross : dir;
            q(hard, ph, other.sh, other.lh, qh);
            q(below, pl, other.sl, other.ll, ql);
            q(above, pu, other.su, other.lu, qu);
            q(row, pr, other.sr, other.lr, qr);
            q(sign, pt, other.st, other.lt, qt);
            qh_s = qh.cwiseQuotient(hard.s);
            qr_s = qr.cwiseQuotient(row.s);
            rhs = -rx + ql.cwiseQuotient(below.s) - qu.cwiseQuotient(above.s);
            if (mh) rhs.noalias() += A.transpose() * qh_s;
            if (me) rhs.noalias() += C.transpose() * qr_s;
            rhs_t = -rt + qr_s + qt.cwiseQuotient(sign.s);
            if (me) {
                qr = Dr.cwiseProduct(rhs_t).cwiseQuotient(T);
                rhs.noalias() -= C.transpose() * qr;
            }
            dir.x = equilibration.cwiseProduct(rhs);
            factor.solveInPlace(dir.x);
            dir.x.array() *= equilibration.array();
            if (me) Cdx.noalias() = C * dir.x;
            if (mh) Adx.noalias() = A * dir.x;
            dir.t = (rhs_t - Dr.cwiseProduct(Cdx)).cwiseQuotient(T);
            dir.sh = Adx + ph;
            dir.sl = dir.x + pl;
            dir.su = -dir.x + pu;
            dir.sr = Cdx + dir.t + pr;
            dir.st = dir.t + pt;
            dir.lh = qh_s - Dh.cwiseProduct(Adx);
            dir.ll = ql.cwiseQuotient(below.s) - Dl.cwiseProduct(dir.x);
            dir.lu = qu.cwiseQuotient(above.s) + Du.cwiseProduct(dir.x);
            dir.lr = qr_s - Dr.cwiseProduct(Cdx + dir.t);
            dir.lt = qt.cwiseQuotient(sign.s) - Dt.cwiseProduct(dir.t);
        };
        const auto lengths = [&](const Direction &dir, double safety) {
            return std::pair{
                std::min({boundary_step(hard.s, dir.sh, safety), boundary_step(below.s, dir.sl, safety),
                          boundary_step(above.s, dir.su, safety), boundary_step(row.s, dir.sr, safety),
                          boundary_step(sign.s, dir.st, safety)}),
                std::min({boundary_step(hard.l, dir.lh, safety), boundary_step(below.l, dir.ll, safety),
                          boundary_step(above.l, dir.lu, safety), boundary_step(row.l, dir.lr, safety),
                          boundary_step(sign.l, dir.lt, safety)})};
        };

        newton(0., nullptr, affine);
        if (!affine.x.allFinite() || !affine.t.allFinite()) break;
        const auto [affine_primal, affine_dual] = lengths(affine, 1.);
        const double mu_affine =
            ((hard.s + affine_primal * affine.sh).dot(hard.l + affine_dual * affine.lh) +
             (below.s + affine_primal * affine.sl).dot(below.l + affine_dual * affine.ll) +
             (above.s + affine_primal * affine.su).dot(above.l + affine_dual * affine.lu) +
             (row.s + affine_primal * affine.sr).dot(row.l + affine_dual * affine.lr) +
             (sign.s + affine_primal * affine.st).dot(sign.l + affine_dual * affine.lt)) / count;
        const double sigma = std::pow(std::clamp(mu_affine / std::max(1.e-300, mu), 0., 1.), 3.);
        newton(sigma * mu, &affine, step);
        if (!step.x.allFinite() || !step.t.allFinite() || !step.lh.allFinite() ||
            !step.lr.allFinite() || !step.ll.allFinite() || !step.lu.allFinite() ||
            !step.lt.allFinite())
            break;
        const auto [alpha_primal, alpha_dual] = lengths(step, .995);
        x += alpha_primal * step.x;
        t += alpha_primal * step.t;
        hard.s += alpha_primal * step.sh;
        below.s += alpha_primal * step.sl;
        above.s += alpha_primal * step.su;
        row.s += alpha_primal * step.sr;
        sign.s += alpha_primal * step.st;
        hard.l += alpha_dual * step.lh;
        below.l += alpha_dual * step.ll;
        above.l += alpha_dual * step.lu;
        row.l += alpha_dual * step.lr;
        sign.l += alpha_dual * step.lt;
        if (!x.allFinite() || !t.allFinite()) break;
    }
    out->step = x.cwiseMax(p.lower).cwiseMin(p.upper);
    x = out->step;
    // Always report the final iterate, including iteration-limit and numeric
    // failures. An unconverged QP never becomes certified by clipping it.
    const bool certified = certify();
    out->converged = out->converged && certified;
    return true;
}

} // namespace sdu_apex::source_sqp
