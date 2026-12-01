#ifndef AMREX_EB2_DIRECTIONAL_C_H_
#define AMREX_EB2_DIRECTIONAL_C_H_

#include <AMReX_EB2_C.H>

namespace amrex::EB2 {

enum DirectionalCoarseningError : int {
    directional_multiple_edge_cuts = 1,
    directional_multiple_face_cuts = 2,
    directional_ambiguous_vertices = 3,
    directional_unsupported_child = 4,
    directional_vanishing_boundary = 5,
    directional_disconnected_fluid = 6,
    directional_disconnected_solid = 7
};

// The directional hierarchy aggregates geometry in physical units.  In
// particular, the scalar EB area and its oriented area vector are distinct
// for a curved surface; the latter is obtained from the face apertures.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real directional_area_scale (GpuArray<Real,AMREX_SPACEDIM> const& h,
                             GpuArray<Real,AMREX_SPACEDIM> const& n) noexcept
{
    Real s = 0.0_rt;
    for (int d = 0; d < AMREX_SPACEDIM; ++d) {
        Real a = n[d];
        for (int e = 0; e < AMREX_SPACEDIM; ++e) {
            if (e != d) { a *= h[e]; }
        }
        s += a*a;
    }
    return std::sqrt(s);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
int directional_edge_cuts (IntVect const& base, int dir, int mask,
                           IntVect const& ratio, Array4<Real const> const& ls) noexcept
{
    IntVect p = base;
    int bit = 0;
    for (int d = 0; d < AMREX_SPACEDIM; ++d) {
        if (d != dir) {
            p[d] += ((mask >> bit) & 1) * ratio[d];
            ++bit;
        }
    }
    int cuts = 0;
    for (int s = 0; s < ratio[dir]; ++s) {
        IntVect q = p;
        ++q[dir];
        cuts += detail::num_cuts(ls(p), ls(q));
        p = q;
    }
    return cuts;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
int check_directional_mvmc (int i, int j, int k, IntVect const& ratio,
                            Array4<Real const> const& ls) noexcept
{
    IntVect base(AMREX_D_DECL(i*ratio[0],j*ratio[1],k*ratio[2]));
    int cuts[AMREX_SPACEDIM][1 << (AMREX_SPACEDIM-1)]{};
    int total = 0;
    for (int d = 0; d < AMREX_SPACEDIM; ++d) {
        for (int m = 0; m < (1 << (AMREX_SPACEDIM-1)); ++m) {
            cuts[d][m] = directional_edge_cuts(base,d,m,ratio,ls);
            if (cuts[d][m] > 1) { return directional_multiple_edge_cuts; }
            total += cuts[d][m];
        }
    }
#if (AMREX_SPACEDIM == 2)
    return total != 0 && total != 2 ? directional_multiple_face_cuts : 0;
#else
    int cut_faces = 0;
    for (int d = 0; d < 3; ++d) {
        for (int side = 0; side < 2; ++side) {
            int n = 0;
            for (int e = 0; e < 3; ++e) {
                if (e == d) { continue; }
                for (int m = 0; m < 4; ++m) {
                    int bit = 0;
                    for (int a = 0; a < d; ++a) {
                        if (a != e) { ++bit; }
                    }
                    if (((m >> bit) & 1) == side) { n += cuts[e][m]; }
                }
            }
            if (n != 0 && n != 2) { return directional_multiple_face_cuts; }
            cut_faces += (n == 2);
        }
    }
    if (cut_faces == 6) {
        int nfluid = 0;
        for (int m = 0; m < 8; ++m) {
            IntVect p = base;
            for (int d = 0; d < 3; ++d) { p[d] += ((m >> d) & 1)*ratio[d]; }
            nfluid += ls(p) < 0.0_rt;
        }
        if (nfluid != 4) { return directional_ambiguous_vertices; }
    }
    return 0;
#endif
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
int coarsen_directional_geometry (int i, int j, int k, Box const& bx, int ngrow,
    IntVect const& ratio, GpuArray<Real,AMREX_SPACEDIM> const& hf,
    Array4<Real> const& cvol, Array4<Real> const& ccent,
    Array4<Real> const& cba, Array4<Real> const& cbc, Array4<Real> const& cbn,
    GpuArray<Array4<Real>,AMREX_SPACEDIM> const& cap,
    GpuArray<Array4<Real>,AMREX_SPACEDIM> const& cfc,
    GpuArray<Array4<Real>,AMREX_SPACEDIM> const& cec,
    Array4<EBCellFlag> const& cflag,
    Array4<Real const> const& fvol, Array4<Real const> const& fcent,
    Array4<Real const> const& fba, Array4<Real const> const& fbc,
    Array4<Real const> const& fbn,
    GpuArray<Array4<Real const>,AMREX_SPACEDIM> const& fap,
    GpuArray<Array4<Real const>,AMREX_SPACEDIM> const& ffc,
    GpuArray<Array4<Real const>,AMREX_SPACEDIM> const& fec,
    Array4<EBCellFlag const> const& fflag, Array4<Real const> const& ls) noexcept
{
    IntVect ci(AMREX_D_DECL(i,j,k));
    IntVect base = ci*ratio;
    int nr[3] = {ratio[0],ratio[1],1};
#if (AMREX_SPACEDIM == 3)
    nr[2] = ratio[2];
#endif
    int ncells = nr[0]*nr[1]*nr[2];
    int error = 0;
    Box gbx = amrex::grow(bx,ngrow);

    if (gbx.contains(ci)) {
        cvol(ci) = 1.0_rt;
        cba(ci) = 0.0_rt;
        for (int d = 0; d < AMREX_SPACEDIM; ++d) {
            ccent(ci,d) = 0.0_rt;
            cbc(ci,d) = -1.0_rt;
            cbn(ci,d) = 0.0_rt;
        }
        cflag(ci).setRegular();
        if (bx.contains(ci)) {
            Real volume = 0.0_rt;
            Real area = 0.0_rt;
            GpuArray<Real,AMREX_SPACEDIM> vm{}, am{}, surface{}, hc{}, normal{};
            bool all_regular = true;
            bool all_covered = true;
            bool fluid[8]{}, solid[8]{};
            for (int oz = 0; oz < nr[2]; ++oz) {
            for (int oy = 0; oy < nr[1]; ++oy) {
            for (int ox = 0; ox < nr[0]; ++ox) {
                IntVect p = base + IntVect(AMREX_D_DECL(ox,oy,oz));
                int id = ox+nr[0]*(oy+nr[1]*oz);
                auto flag = fflag(p);
                all_regular = all_regular && flag.isRegular();
                all_covered = all_covered && flag.isCovered();
                // A grid-aligned EB can have a single-valued child with
                // exactly unit fluid fraction.  Its zero-volume solid must
                // not become a disconnected component in the phase graph.
                fluid[id] = fvol(p) > 0.0_rt;
                solid[id] = fvol(p) < 1.0_rt;
                if (!flag.isRegular() && !flag.isCovered() && !flag.isSingleValued()) {
                    error = directional_unsupported_child;
                }
                Real vf = fvol(p);
                volume += vf;
                int off[3] = {ox,oy,oz};
                for (int d = 0; d < AMREX_SPACEDIM; ++d) {
                    if (vf > 0.0_rt) {
                        vm[d] += vf*((Real(off[d])+0.5_rt+fcent(p,d))/Real(ratio[d])-0.5_rt);
                    }
                }
                if (flag.isSingleValued()) {
                    for (int d = 0; d < AMREX_SPACEDIM; ++d) { normal[d] = fbn(p,d); }
                    Real a = fba(p)*directional_area_scale(hf,normal);
                    area += a;
                    for (int d = 0; d < AMREX_SPACEDIM; ++d) {
                        am[d] += a*((Real(off[d])+0.5_rt+fbc(p,d))/Real(ratio[d])-0.5_rt);
                    }
                }
            }}}
            if (all_covered) {
                cvol(ci) = 0.0_rt;
                cflag(ci).setCovered();
            } else if (!all_regular) {
                cvol(ci) = volume/Real(ncells);
                cflag(ci).setSingleValued();
                for (int d = 0; d < AMREX_SPACEDIM; ++d) {
                    ccent(ci,d) = volume > 0.0_rt ? vm[d]/volume : 0.0_rt;
                    cbc(ci,d) = area > 0.0_rt ? am[d]/area : -1.0_rt;
                    hc[d] = hf[d]*Real(ratio[d]);
                    // Internal fine faces cancel.  This vector also remains
                    // valid when the children themselves aggregate a curve.
                    int nt[3] = {nr[0],nr[1],nr[2]};
                    nt[d] = 1;
                    Real da = 0.0_rt;
                    for (int oz = 0; oz < nt[2]; ++oz) {
                    for (int oy = 0; oy < nt[1]; ++oy) {
                    for (int ox = 0; ox < nt[0]; ++ox) {
                        IntVect lo = base + IntVect(AMREX_D_DECL(ox,oy,oz));
                        IntVect hi = lo;
                        hi[d] += ratio[d];
                        da += fap[d](lo)-fap[d](hi);
                    }}}
                    for (int e = 0; e < AMREX_SPACEDIM; ++e) {
                        if (e != d) { da *= hf[e]; }
                    }
                    surface[d] = da;
                }
                Real norm = 0.0_rt;
                for (int d = 0; d < AMREX_SPACEDIM; ++d) { norm += surface[d]*surface[d]; }
                norm = std::sqrt(norm);
                if (norm == 0.0_rt || area == 0.0_rt) {
                    error = directional_vanishing_boundary;
                } else {
                    for (int d = 0; d < AMREX_SPACEDIM; ++d) {
                        normal[d] = surface[d]/norm;
                        cbn(ci,d) = normal[d];
                    }
                    cba(ci) = area/directional_area_scale(hc,normal);
                }

                // A single-valued parent cannot combine disconnected fluid
                // or solid pieces.  At most eight children are present.
                for (int phase = 0; phase < 2; ++phase) {
                    bool seen[8]{};
                    int queue[8]{};
                    int head = 0, tail = 0;
                    for (int id = 0; id < ncells; ++id) {
                        if ((phase == 0 ? fluid[id] : solid[id])) {
                            queue[tail++] = id;
                            seen[id] = true;
                            break;
                        }
                    }
                    while (head < tail) {
                        int id = queue[head++];
                        int pos[3] = {id%nr[0],(id/nr[0])%nr[1],id/(nr[0]*nr[1])};
                        for (int d = 0; d < AMREX_SPACEDIM; ++d) {
                            for (int step = -1; step <= 1; step += 2) {
                                int q[3] = {pos[0],pos[1],pos[2]};
                                q[d] += step;
                                if (q[d] < 0 || q[d] >= nr[d]) { continue; }
                                int other = q[0]+nr[0]*(q[1]+nr[1]*q[2]);
                                if (seen[other] || !(phase == 0 ? fluid[other] : solid[other])) { continue; }
                                IntVect face = base+IntVect(AMREX_D_DECL(pos[0],pos[1],pos[2]));
                                if (step > 0) { ++face[d]; }
                                Real aperture = fap[d](face);
                                if (phase == 0 ? aperture > 0.0_rt : aperture < 1.0_rt) {
                                    seen[other] = true;
                                    queue[tail++] = other;
                                }
                            }
                        }
                    }
                    for (int id = 0; id < ncells; ++id) {
                        if ((phase == 0 ? fluid[id] : solid[id]) && !seen[id]) {
                            error = phase == 0 ? directional_disconnected_fluid
                                               : directional_disconnected_solid;
                        }
                    }
                }
            }
        }
    }

    for (int d = 0; d < AMREX_SPACEDIM; ++d) {
        Box facebox = amrex::surroundingNodes(bx,d);
        if (amrex::surroundingNodes(gbx,d).contains(ci)) {
            cap[d](ci) = 1.0_rt;
            for (int c = 0; c < AMREX_SPACEDIM-1; ++c) { cfc[d](ci,c) = 0.0_rt; }
            if (facebox.contains(ci)) {
                int nt[3] = {nr[0],nr[1],nr[2]};
                nt[d] = 1;
                Real a = 0.0_rt;
                GpuArray<Real,AMREX_SPACEDIM-1> moment{};
                for (int oz = 0; oz < nt[2]; ++oz) {
                for (int oy = 0; oy < nt[1]; ++oy) {
                for (int ox = 0; ox < nt[0]; ++ox) {
                    IntVect p = base+IntVect(AMREX_D_DECL(ox,oy,oz));
                    Real af = fap[d](p);
                    a += af;
                    int off[3] = {ox,oy,oz};
                    int c = 0;
                    for (int e = 0; e < AMREX_SPACEDIM; ++e) {
                        if (e != d) {
                            moment[c] += af*((Real(off[e])+0.5_rt+ffc[d](p,c))/Real(ratio[e])-0.5_rt);
                            ++c;
                        }
                    }
                }}}
                cap[d](ci) = a/Real(ncells/ratio[d]);
                for (int c = 0; c < AMREX_SPACEDIM-1; ++c) {
                    cfc[d](ci,c) = a > 0.0_rt ? moment[c]/a : 0.0_rt;
                }
            }
        }

        IntVect edge_type(1);
        edge_type[d] = 0;
        if (amrex::convert(gbx,edge_type).contains(ci)) {
            cec[d](ci) = 1.0_rt;
            if (amrex::convert(bx,edge_type).contains(ci)) {
                Real length = 0.0_rt, moment = 0.0_rt;
                for (int s = 0; s < ratio[d]; ++s) {
                    IntVect p = base;
                    p[d] += s;
                    Real ec = fec[d](p);
                    Real l;
                    Real x = ec;
                    if (ec == 1.0_rt) { l = 1.0_rt; x = 0.0_rt; }
                    else if (ec == -1.0_rt) { l = 0.0_rt; x = 0.0_rt; }
                    else {
                        l = ls(p) < 0.0_rt ? 2.0_rt*(ec+0.5_rt) : 2.0_rt*(0.5_rt-ec);
                        l = amrex::Clamp(l,0.0_rt,1.0_rt);
                    }
                    length += l;
                    moment += l*((Real(s)+0.5_rt+x)/Real(ratio[d])-0.5_rt);
                }
                cec[d](ci) = length == 0.0_rt ? -1.0_rt
                    : (length == Real(ratio[d]) ? 1.0_rt : moment/length);
            }
        }
    }
    return error;
}

}
#endif
