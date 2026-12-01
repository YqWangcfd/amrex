#include <AMReX.H>
#include <AMReX_BoxIterator.H>
#include <AMReX_EB2.H>
#include <AMReX_EB2_IF_Plane.H>
#include <AMReX_EB2_IF_Box.H>
#include <AMReX_EB2_IF_Sphere.H>
#include <AMReX_EBFabFactory.H>
#include <AMReX_MultiCutFab.H>
#include <AMReX_Print.H>

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <string>

namespace {
using namespace amrex;
constexpr Real tol = Real(8192) * std::numeric_limits<Real>::epsilon();

struct Checks {
    int failures = 0;
    void near(std::string const& label, Real value, Real exact, Real scale = Real(1)) {
        if (!std::isfinite(value) || std::abs(value - exact) > tol * std::max(Real(1), scale)) {
            ++failures;
            Print() << "FAIL " << label << " actual=" << value << " expected=" << exact << '\n';
        }
    }
    void require(std::string const& label, bool condition) {
        if (!condition) { ++failures; Print() << "FAIL " << label << '\n'; }
    }
};

void gather(MultiFab const& mf, FArrayBox& dst) {
    for (MFIter mfi(mf); mfi.isValid(); ++mfi) {
        for (BoxIterator bit(mfi.validbox()); bit.ok(); ++bit) {
            for (int n = 0; n < mf.nComp(); ++n) { dst(bit(), n) = mf[mfi](bit(), n); }
        }
    }
}

struct Data {
    Geometry geom;
    FArrayBox vf, vc, area, bc, normal;
    Array<FArrayBox, AMREX_SPACEDIM> ap, fc;
    explicit Data(Geometry const& g, int max_box) : geom(g), vf(g.Domain(), 1),
        vc(g.Domain(), AMREX_SPACEDIM), area(g.Domain(), 1),
        bc(g.Domain(), AMREX_SPACEDIM), normal(g.Domain(), AMREX_SPACEDIM) {
        BoxArray ba(g.Domain());
        ba.maxSize(max_box);
        DistributionMapping dm(ba);
        auto factory = makeEBFabFactory(g, ba, dm, {0,0,0}, EBSupport::full);
        gather(factory->getVolFrac(), vf);
        gather(factory->getCentroid().ToMultiFab(0,0), vc);
        gather(factory->getBndryArea().ToMultiFab(0,0), area);
        gather(factory->getBndryCent().ToMultiFab(0,0), bc);
        gather(factory->getBndryNormal().ToMultiFab(0,0), normal);
        for (int d = 0; d < AMREX_SPACEDIM; ++d) {
            Box face = amrex::surroundingNodes(g.Domain(), d);
            ap[d].resize(face, 1);
            fc[d].resize(face, AMREX_SPACEDIM - 1);
            gather(factory->getAreaFrac()[d]->ToMultiFab(1,0), ap[d]);
            gather(factory->getFaceCent()[d]->ToMultiFab(0,0), fc[d]);
        }
    }
    Real volume() const {
        auto dx = geom.CellSizeArray();
        return AMREX_D_TERM(dx[0], *dx[1], *dx[2]);
    }
    Real face_area(int d) const { return volume() / geom.CellSize(d); }
    Real position(IntVect const& iv, int d, Real centroid) const {
        return geom.ProbLo(d) + (Real(iv[d]) + Real(0.5) + centroid) * geom.CellSize(d);
    }
    Real boundary_area(IntVect const& iv) const {
        auto dx = geom.CellSizeArray();
        Real sum = 0;
        for (int d = 0; d < AMREX_SPACEDIM; ++d) {
            Real a = normal(iv,d) * volume() / dx[d];
            sum += a*a;
        }
        return area(iv) * std::sqrt(sum);
    }
    Real area_vector(IntVect const& iv, int d) const {
        IntVect high = iv; ++high[d];
        return (ap[d](iv) - ap[d](high)) * face_area(d);
    }
};

void check_cell_aggregation(Checks& checks, Data const& fine, Data const& coarse) {
    IntVect ratio;
    for (int d = 0; d < AMREX_SPACEDIM; ++d) {
        ratio[d] = fine.geom.Domain().length(d) / coarse.geom.Domain().length(d);
    }
    for (BoxIterator bit(coarse.geom.Domain()); bit.ok(); ++bit) {
        auto const c = bit();
        Box const children = amrex::refine(Box(c,c), ratio);
        Real fluid_volume = 0, eb_area = 0;
        RealArray volume_moment{}, eb_moment{}, eb_vector{};
        for (BoxIterator child(children); child.ok(); ++child) {
            auto const f = child();
            Real v = fine.vf(f) * fine.volume();
            Real a = fine.boundary_area(f);
            fluid_volume += v; eb_area += a;
            for (int d = 0; d < AMREX_SPACEDIM; ++d) {
                volume_moment[d] += v * fine.position(f,d,fine.vc(f,d));
                eb_moment[d] += a * fine.position(f,d,fine.bc(f,d));
                eb_vector[d] += fine.area_vector(f,d);
            }
        }
        Real cv = coarse.vf(c) * coarse.volume();
        Real ca = coarse.boundary_area(c);
        checks.near("fluid volume", cv, fluid_volume, coarse.volume());
        checks.near("EB scalar area", ca, eb_area);
        for (int d = 0; d < AMREX_SPACEDIM; ++d) {
            checks.near("volume first moment", cv * coarse.position(c,d,coarse.vc(c,d)),
                        volume_moment[d]);
            checks.near("EB first moment", ca * coarse.position(c,d,coarse.bc(c,d)),
                        eb_moment[d]);
            checks.near("EB area vector closure", coarse.area_vector(c,d), eb_vector[d]);
        }
        if (ca > Real(0)) {
            Real norm2 = 0;
            Real vector_norm2 = 0;
            for (int d = 0; d < AMREX_SPACEDIM; ++d) { norm2 += coarse.normal(c,d)*coarse.normal(c,d); }
            for (int d = 0; d < AMREX_SPACEDIM; ++d) {
                Real const component = coarse.area_vector(c,d);
                vector_norm2 += component * component;
            }
            checks.near("physical normal length", norm2, Real(1));
            if (vector_norm2 > Real(0)) {
                Real const vector_norm = std::sqrt(vector_norm2);
                for (int d = 0; d < AMREX_SPACEDIM; ++d) {
                    checks.near("physical normal direction", coarse.normal(c,d),
                                coarse.area_vector(c,d) / vector_norm);
                }
            }
        }
    }
    for (int d = 0; d < AMREX_SPACEDIM; ++d) {
        Box const coarse_faces = amrex::surroundingNodes(coarse.geom.Domain(), d);
        for (BoxIterator bit(coarse_faces); bit.ok(); ++bit) {
            IntVect const c = bit();
            IntVect lo = c * ratio;
            IntVect hi = lo + ratio - IntVect(1); hi[d] = lo[d];
            Box const children(lo, hi);
            Real open_area = 0;
            RealArray moment{};
            for (BoxIterator child(children); child.ok(); ++child) {
                IntVect const f = child();
                Real a = fine.ap[d](f) * fine.face_area(d);
                open_area += a;
                for (int q = 0, comp = 0; q < AMREX_SPACEDIM; ++q) {
                    if (q == d) { continue; }
                    moment[q] += a * fine.position(f,q,fine.fc[d](f,comp++));
                }
            }
            Real a = coarse.ap[d](c) * coarse.face_area(d);
            checks.near("open face area", a, open_area);
            for (int q = 0, comp = 0; q < AMREX_SPACEDIM; ++q) {
                if (q == d) { continue; }
                checks.near("open face first moment", a * coarse.position(c,q,coarse.fc[d](c,comp++)), moment[q]);
            }
        }
    }
}

void check_simplex(Checks& checks, Data const& data, Real intercept) {
    IntVect iv;
    for (int d = 0; d < AMREX_SPACEDIM; ++d) {
        iv[d] = static_cast<int>(std::lround(-data.geom.ProbLo(d) / data.geom.CellSize(d)));
    }
    Real volume = std::pow(intercept, AMREX_SPACEDIM);
    Real area = std::sqrt(Real(AMREX_SPACEDIM)) * std::pow(intercept, AMREX_SPACEDIM-1);
    for (int n = 2; n <= AMREX_SPACEDIM; ++n) { volume /= Real(n); }
    for (int n = 2; n < AMREX_SPACEDIM; ++n) { area /= Real(n); }
    checks.near("analytic simplex volume", data.vf(iv)*data.volume(), volume);
    checks.near("analytic simplex EB area", data.boundary_area(iv), area);
    for (int d = 0; d < AMREX_SPACEDIM; ++d) {
        checks.near("analytic simplex volume centroid", data.position(iv,d,data.vc(iv,d)),
                    intercept / Real(AMREX_SPACEDIM+1));
        checks.near("analytic simplex EB centroid", data.position(iv,d,data.bc(iv,d)),
                    intercept / Real(AMREX_SPACEDIM));
        checks.near("analytic simplex physical normal", data.normal(iv,d),
                    Real(1)/std::sqrt(Real(AMREX_SPACEDIM)));
        Real open = std::pow(intercept, AMREX_SPACEDIM-1);
        for (int n = 2; n < AMREX_SPACEDIM; ++n) { open /= Real(n); }
        checks.near("analytic simplex face area", data.ap[d](iv)*data.face_area(d), open);
    }
}

void check_aligned_boundary(Checks& checks) {
    RealBox physical({AMREX_D_DECL(0.0,0.0,0.0)},
                     {AMREX_D_DECL(1.0,1.0,1.0)});
    Array<int,AMREX_SPACEDIM> periodic{};
    Geometry fine(Box(IntVect(0),IntVect(15)),&physical,0,periodic.data());
    IntVect ratio(1); ratio[1] = 2;
    Geometry coarse = amrex::coarsen(fine,ratio);
    EB2::PlaneIF plane({AMREX_D_DECL(.5,0.0,0.0)},
                       {AMREX_D_DECL(1.0,0.0,0.0)});
    EB2::Build(EB2::makeShop(plane),Vector<Geometry>{fine,coarse},4);
    {
        Data f(fine,4), c(coarse,4);
        int zero_solid_children = 0;
        Real fluid_volume = 0, area = 0;
        for (BoxIterator bit(fine.Domain()); bit.ok(); ++bit) {
            auto const cell = bit();
            Real const a = f.boundary_area(cell);
            zero_solid_children += f.vf(cell) == Real(1) && a > Real(0);
            fluid_volume += f.vf(cell)*f.volume();
            area += a;
        }
        checks.require("aligned boundary has zero-volume solid children",zero_solid_children > 0);
        checks.near("aligned boundary fluid volume",fluid_volume,Real(.5));
        checks.near("aligned boundary area",area,Real(1));
        check_cell_aggregation(checks,f,c);
    }
    EB2::IndexSpace::pop();
    Print() << "grid-aligned boundary completed; failures=" << checks.failures << '\n';
}

template<class IF>
void run(Checks& checks, std::string const& name, IF const& implicit,
         Vector<IntVect> const& ratios, bool analytic) {
    Box const domain(IntVect(0), IntVect(15));
    RealArray const spacing{{AMREX_D_DECL(Real(.125),Real(.1),Real(.15))}};
    RealArray lo{}, hi{};
    for (int d = 0; d < AMREX_SPACEDIM; ++d) { lo[d] = -Real(4)*spacing[d]; hi[d] = Real(12)*spacing[d]; }
    RealBox real_box(lo.data(),hi.data());
    Array<int, AMREX_SPACEDIM> periodic{{AMREX_D_DECL(0,0,0)}};
    Vector<Geometry> geometry;
    geometry.emplace_back(domain, &real_box, 0, periodic.data());
    for (auto const& ratio : ratios) { geometry.push_back(amrex::coarsen(geometry.back(),ratio)); }
    EB2::Build(EB2::makeShop(implicit), geometry, 4, false);
    {
        Vector<std::unique_ptr<Data>> levels;
        for (auto const& geom : geometry) { levels.push_back(std::make_unique<Data>(geom,4)); }
        for (int lev = 0; lev < int(levels.size()); ++lev) {
            if (analytic) { check_simplex(checks,*levels[lev],Real(.04)); }
            if (lev > 0) { check_cell_aggregation(checks,*levels[lev-1],*levels[lev]); }
        }
    }
    EB2::IndexSpace::pop();
    Print() << name << " completed; failures=" << checks.failures << '\n';
}
}

int main(int argc, char* argv[]) {
    amrex::Initialize(argc,argv);
    int failures = 0;
    {
        bool reject_edge = false;
        ParmParse("test").query("reject_edge",reject_edge);
        if (reject_edge) {
            RealBox physical({AMREX_D_DECL(0.0,0.0,0.0)},
                             {AMREX_D_DECL(1.0,1.0,1.0)});
            Array<int,AMREX_SPACEDIM> periodic{};
            Geometry fine(Box(IntVect(0),IntVect(15)),&physical,0,periodic.data());
            IntVect ratio(1); ratio[0] = 2;
            // The fine node x=7/16 lies inside the slab, whereas its two
            // coarse-edge endpoints lie in fluid.  Both fine cuts are valid.
            EB2::BoxIF slab({AMREX_D_DECL(.41,-1.0,-1.0)},
                            {AMREX_D_DECL(.46,2.0,2.0)},false);
            EB2::Build(EB2::makeShop(slab),Vector<Geometry>{fine,amrex::coarsen(fine,ratio)},4);
            Abort("Unresolved coarse edge was accepted");
        }
        Checks checks;
        check_aligned_boundary(checks);
        EB2::PlaneIF const plane({AMREX_D_DECL(Real(.04),Real(0),Real(0))},
                                  {AMREX_D_DECL(Real(1),Real(1),Real(1))});
        Vector<IntVect> ratios;
        for (int d = 0; d < AMREX_SPACEDIM; ++d) {
            IntVect r(1); r[d] = 2;
            run(checks,"plane directional",plane,{r},true);
        }
        IntVect first{AMREX_D_DECL(1,2,1)};
        IntVect second{AMREX_D_DECL(2,1,2)};
        run(checks,"plane mixed hierarchy",plane,{first,second},true);
        run(checks,"plane isotropic vector hierarchy",plane,{IntVect(2)},true);
        // This sphere patch is monotone in every coordinate over the domain,
        // so aggregation cannot introduce an unresolved double edge crossing.
        EB2::SphereIF const sphere(Real(2)*std::sqrt(Real(AMREX_SPACEDIM))+Real(.2),
                                   {AMREX_D_DECL(Real(-2),Real(-2),Real(-2))}, false);
        run(checks,"curved mixed hierarchy",sphere,{first,second},false);
        failures = checks.failures;
        Print() << "Directional EB geometry: " << failures << " failure(s)\n";
    }
    amrex::Finalize();
    return failures == 0 ? 0 : 1;
}
