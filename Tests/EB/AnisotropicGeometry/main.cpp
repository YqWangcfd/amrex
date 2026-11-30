#include <AMReX.H>
#include <AMReX_BoxIterator.H>
#include <AMReX_EB2.H>
#include <AMReX_EB2_IF_Plane.H>
#include <AMReX_EBFabFactory.H>
#include <AMReX_EBMultiFabUtil.H>
#include <AMReX_EB_utils.H>
#include <AMReX_MultiCutFab.H>
#include <AMReX_MultiFab.H>
#include <AMReX_Print.H>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <string>

namespace {

using namespace amrex;

constexpr Real tolerance = Real(4096.0) * std::numeric_limits<Real>::epsilon();

struct Checks {
    int failures = 0;

    void near(std::string const& name, Real actual, Real expected,
              Real allowed_error = tolerance)
    {
        if (!std::isfinite(actual) || std::abs(actual - expected) > allowed_error) {
            ++failures;
            Print() << "FAIL " << name << ": actual=" << std::setprecision(17)
                    << actual << " expected=" << expected << '\n';
        }
    }

    void require(std::string const& name, bool condition)
    {
        if (!condition) {
            ++failures;
            Print() << "FAIL " << name << '\n';
        }
    }
};

Real cell_volume(Geometry const& geom)
{
    auto const dx = geom.CellSizeArray();
    return AMREX_D_TERM(dx[0], * dx[1], * dx[2]);
}

void check_simplex_cell(Checks& checks, std::string const& label,
                        Geometry const& geom, EBFArrayBoxFactory const& factory,
                        IntVect const& target, Real intercept)
{
    // The target cell begins at the origin and contains the entire simplex
    // x+y(+z)<intercept in its positive orthant.
    Real simplex_volume = std::pow(intercept, AMREX_SPACEDIM);
    for (int d = 2; d <= AMREX_SPACEDIM; ++d) {
        simplex_volume /= Real(d);
    }
    Real const expected_fraction = simplex_volume / cell_volume(geom);
    Real const expected_centroid = intercept / Real(AMREX_SPACEDIM + 1);
    auto const dx = geom.CellSizeArray();
    auto const problo = geom.ProbLoArray();
    auto const& vf = factory.getVolFrac();
    auto const& flags = factory.getMultiEBCellFlagFab();
    auto const& cent = factory.getCentroid();
    bool found = false;

    for (MFIter mfi(vf); mfi.isValid(); ++mfi) {
        if (!mfi.validbox().contains(target)) {
            continue;
        }
        found = true;
        auto const flag = flags[mfi](target);
        checks.require(label + " target is single-valued", flag.isSingleValued());
        if (!flag.isSingleValued()) {
            continue;
        }
        Real const actual_fraction = vf[mfi](target);
        checks.near(label + " volume fraction", actual_fraction, expected_fraction);
        Print() << label << " volume_fraction=" << std::setprecision(17)
                << actual_fraction << " expected=" << expected_fraction << '\n';
        for (int d = 0; d < AMREX_SPACEDIM; ++d) {
            Real const physical_centroid = problo[d] +
                (Real(target[d]) + Real(0.5) + cent[mfi](target, d)) * dx[d];
            checks.near(label + " physical volume centroid[" + std::to_string(d) + "]",
                        physical_centroid, expected_centroid);
            Print() << label << " centroid[" << d << "]=" << physical_centroid
                    << " expected=" << expected_centroid << '\n';
        }
    }
    checks.require(label + " target exists", found);
}

Real volume_sum(EBFArrayBoxFactory const& factory, Geometry const& geom)
{
    auto const& vf = factory.getVolFrac();
    Real total = Real(0.0);
    for (MFIter mfi(vf); mfi.isValid(); ++mfi) {
        for (BoxIterator bit(mfi.validbox()); bit.ok(); ++bit) {
            total += vf[mfi](bit());
        }
    }
    ParallelDescriptor::ReduceRealSum(total);
    return total * cell_volume(geom);
}

void check_normals(Checks& checks, std::string const& label,
                   EBFArrayBoxFactory const& factory)
{
    auto const& flags = factory.getMultiEBCellFlagFab();
    auto const& normals = factory.getBndryNormal();
    int count = 0;
    Real max_error = Real(0.0);
    bool finite = true;
    for (MFIter mfi(flags); mfi.isValid(); ++mfi) {
        if (flags[mfi].getType(mfi.validbox()) != FabType::singlevalued) {
            continue;
        }
        for (BoxIterator bit(mfi.validbox()); bit.ok(); ++bit) {
            auto const& iv = bit();
            if (!flags[mfi](iv).isSingleValued()) {
                continue;
            }
            ++count;
            Real norm2 = Real(0.0);
            for (int d = 0; d < AMREX_SPACEDIM; ++d) {
                Real const component = normals[mfi](iv, d);
                finite = finite && std::isfinite(component);
                norm2 += component * component;
            }
            max_error = std::max(max_error, std::abs(norm2 - Real(1.0)));
        }
    }
    checks.require(label + " has cut-cell normals", count > 0);
    checks.require(label + " normals are finite", finite);
    checks.near(label + " squared normal length", max_error, Real(0.0));
}

void check_constant_divergence(Checks& checks, std::string const& label,
                                Geometry const& geom, EBFArrayBoxFactory const& factory)
{
    auto const& ba = factory.boxArray();
    auto const& dm = factory.DistributionMap();
    RealArray const velocity{{AMREX_D_DECL(Real(0.3), Real(-0.2), Real(0.4))}};
    Array<MultiFab, AMREX_SPACEDIM> face_velocity;
    Array<MultiFab const*, AMREX_SPACEDIM> face_ptr;
    MultiFab divu(ba, dm, 1, 0, MFInfo(), factory);
    MultiFab wall_velocity(ba, dm, AMREX_SPACEDIM, 0, MFInfo(), factory);
    for (int d = 0; d < AMREX_SPACEDIM; ++d) {
        face_velocity[d].define(amrex::convert(ba, IntVect::TheDimensionVector(d)), dm, 1, 0);
        face_velocity[d].setVal(velocity[d]);
        face_ptr[d] = &face_velocity[d];
        wall_velocity.setVal(velocity[d], d, 1, 0);
    }
    EB_computeDivergence(divu, face_ptr, geom, true, wall_velocity);
    IntVect const target(2);
    for (MFIter mfi(divu); mfi.isValid(); ++mfi) {
        if (mfi.validbox().contains(target)) {
            checks.near(label + " constant-vector EB divergence", divu[mfi](target),
                        Real(0.0), Real(128.0) * tolerance);
            Print() << label << " constant_divergence=" << divu[mfi](target)
                    << " expected=0\n";
        }
    }
}

void check_signed_distance(Checks& checks, std::string const& label,
                           EBFArrayBoxFactory const& factory, Real intercept)
{
    MultiFab distance(amrex::convert(factory.boxArray(), IntVect::TheNodeVector()),
                      factory.DistributionMap(), 1, 0);
    FillSignedDistance(distance, *factory.getEBLevel(), factory, 1, true);
    IntVect const origin_node(2);
    for (MFIter mfi(distance); mfi.isValid(); ++mfi) {
        if (mfi.validbox().contains(origin_node)) {
            checks.near(label + " signed distance at physical origin",
                        distance[mfi](origin_node), intercept / std::sqrt(Real(AMREX_SPACEDIM)));
            Print() << label << " signed_distance=" << distance[mfi](origin_node)
                    << " expected=" << intercept / std::sqrt(Real(AMREX_SPACEDIM)) << '\n';
        }
    }
}

void run_case(Checks& checks, std::string const& name,
              RealArray const& spacing, Real intercept)
{
    Box const fine_domain(IntVect(0), IntVect(7));
    RealArray problo;
    RealArray probhi;
    for (int d = 0; d < AMREX_SPACEDIM; ++d) {
        problo[d] = -Real(2.0) * spacing[d];
        probhi[d] = Real(6.0) * spacing[d];
    }
    RealBox const real_box(problo.data(), probhi.data());
    Array<int, AMREX_SPACEDIM> const periodic{{AMREX_D_DECL(0, 0, 0)}};
    Geometry const fine_geom(fine_domain, &real_box, 0, periodic.data());
    Geometry const coarse_geom(amrex::coarsen(fine_domain, 2), &real_box,
                               0, periodic.data());
    EB2::PlaneIF const plane({AMREX_D_DECL(intercept, Real(0.0), Real(0.0))},
                              {AMREX_D_DECL(Real(1.0), Real(1.0), Real(1.0))});
    auto const shop = EB2::makeShop(plane);

    // Keep the analytic plane outside the domain, too: domain-face extension
    // would change the geometry used by the boundary cut cells.
    EB2::Build(shop, fine_geom, 1, 1, 4, true, false);
    {
        BoxArray fine_ba(fine_domain);
        BoxArray coarse_ba(coarse_geom.Domain());
        DistributionMapping fine_dm(fine_ba);
        DistributionMapping coarse_dm(coarse_ba);
        auto const fine = makeEBFabFactory(fine_geom, fine_ba, fine_dm,
                                           {0, 0, 0}, EBSupport::full);
        auto const coarse = makeEBFabFactory(coarse_geom, coarse_ba, coarse_dm,
                                             {0, 0, 0}, EBSupport::full);
        check_simplex_cell(checks, name + " fine", fine_geom, *fine, IntVect(2), intercept);
        check_simplex_cell(checks, name + " coarse", coarse_geom, *coarse, IntVect(1), intercept);
        Real const fine_volume = volume_sum(*fine, fine_geom);
        Real const coarse_volume = volume_sum(*coarse, coarse_geom);
        checks.near(name + " coarsened fluid volume", coarse_volume, fine_volume,
                    tolerance * std::max(Real(1.0), fine_volume));
        check_normals(checks, name + " fine", *fine);
        check_normals(checks, name + " coarse", *coarse);
        check_constant_divergence(checks, name, fine_geom, *fine);
        check_signed_distance(checks, name, *fine, intercept);
    }
    EB2::IndexSpace::pop();
}

} // namespace

int main(int argc, char* argv[])
{
    amrex::Initialize(argc, argv);
    int failures = 0;
    {
        Checks checks;
        run_case(checks, "isotropic", {AMREX_D_DECL(Real(1.0), Real(1.0), Real(1.0))},
                  Real(0.9));
        run_case(checks, "anisotropic_xy", {AMREX_D_DECL(Real(2.0), Real(1.0), Real(1.0))},
                  Real(0.9));
#if (AMREX_SPACEDIM == 3)
        run_case(checks, "anisotropic_xyz", {Real(2.0), Real(1.0), Real(0.5)}, Real(0.4));
#endif
        failures = checks.failures;
        amrex::Print() << "Anisotropic EB geometry: " << failures << " failure(s)\n";
    }
    amrex::Finalize();
    return failures == 0 ? 0 : 1;
}
