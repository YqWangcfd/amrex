
template <typename G>
IndexSpaceImp<G>::IndexSpaceImp (const G& gshop, const Geometry& geom,
                                 int required_coarsening_level,
                                 int max_coarsening_level,
                                 int ngrow, bool build_coarse_level_by_coarsening,
                                 bool extend_domain_face, int num_coarsen_opt)
    : m_gshop(gshop),
      m_build_coarse_level_by_coarsening(build_coarse_level_by_coarsening),
      m_extend_domain_face(extend_domain_face),
      m_num_coarsen_opt(num_coarsen_opt)
{
    // build finest level (i.e., level 0) first
    AMREX_ALWAYS_ASSERT(required_coarsening_level >= 0 && required_coarsening_level <= 30);
    max_coarsening_level = std::max(required_coarsening_level,max_coarsening_level);
    max_coarsening_level = std::min(30,max_coarsening_level);

    int ngrow_finest = std::max(ngrow,0);
    for (int i = 1; i <= required_coarsening_level; ++i) {
        ngrow_finest *= 2;
    }

    m_geom.push_back(geom);
    m_domain.push_back(geom.Domain());
    m_ngrow.push_back(ngrow_finest);
    m_gslevel.reserve(max_coarsening_level+1);
    m_gslevel.emplace_back(this, gshop, geom, EB2::max_grid_size, ngrow_finest, extend_domain_face,
                           num_coarsen_opt);

    for (int ilev = 1; ilev <= max_coarsening_level; ++ilev)
    {
        bool coarsenable = m_geom.back().Domain().coarsenable(2,2);
        if (!coarsenable) {
            if (ilev <= required_coarsening_level) {
                amrex::Abort("IndexSpaceImp: domain is not coarsenable at level "+std::to_string(ilev));
            } else {
                break;
            }
        }

        int ng = (ilev > required_coarsening_level) ? 0 : m_ngrow.back()/2;

        Box cdomain = amrex::coarsen(m_geom.back().Domain(),2);
        Geometry cgeom = amrex::coarsen(m_geom.back(),2);
        m_gslevel.emplace_back(this, ilev, EB2::max_grid_size, ng, cgeom, m_gslevel[ilev-1]);
        if (!m_gslevel.back().isOK()) {
            m_gslevel.pop_back();
            if (ilev <= required_coarsening_level) {
                if (build_coarse_level_by_coarsening) {
                    amrex::Abort("Failed to build required coarse EB level "+std::to_string(ilev));
                } else {
                    m_gslevel.emplace_back(this, gshop, cgeom, EB2::max_grid_size, ng, extend_domain_face,
                                           num_coarsen_opt-ilev);
                }
            } else {
                break;
            }
        }
        m_geom.push_back(cgeom);
        m_domain.push_back(cdomain);
        m_ngrow.push_back(ng);
    }
}


template <typename G>
IndexSpaceImp<G>::IndexSpaceImp (const G& gshop, const Vector<Geometry>& geom,
                                 int ngrow, bool extend_domain_face, int num_coarsen_opt)
    : m_gshop(gshop), m_build_coarse_level_by_coarsening(true),
      m_extend_domain_face(extend_domain_face), m_num_coarsen_opt(num_coarsen_opt)
{
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!geom.empty(),"EB2::Build: geometry hierarchy is empty");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(geom.size() <= 31,"EB2::Build: too many geometry levels");
    Vector<IntVect> ratios;
    for (int lev = 0; lev < int(geom.size()); ++lev) {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(geom[lev].IsCartesian(),
                                        "EB2 directional geometry requires Cartesian coordinates");
        if (lev == 0) { continue; }
        IntVect ratio(1);
        bool refined = false;
        for (int d = 0; d < AMREX_SPACEDIM; ++d) {
            int nf = geom[lev-1].Domain().length(d);
            int nc = geom[lev].Domain().length(d);
            ratio[d] = nf/nc;
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(nf == nc*ratio[d] &&
                                            (ratio[d] == 1 || ratio[d] == 2),
                                            "EB2 directional refinement ratios must have components 1 or 2");
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
                geom[lev].ProbLo(d) == geom[0].ProbLo(d) &&
                geom[lev].ProbHi(d) == geom[0].ProbHi(d) &&
                geom[lev].isPeriodic(d) == geom[0].isPeriodic(d),
                "EB2 directional levels must share their physical domain and periodicity");
            refined = refined || ratio[d] == 2;
        }
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(refined &&
            geom[lev-1].Domain().coarsenable(ratio) &&
            amrex::coarsen(geom[lev-1].Domain(),ratio) == geom[lev].Domain(),
            "EB2 directional geometry domains must form an aligned finest-to-coarsest hierarchy");
        ratios.push_back(ratio);
    }
    m_gslevel.reserve(geom.size());
    int finest_ngrow = std::max(ngrow,0);
    for (int lev = 1; lev < int(geom.size()); ++lev) { finest_ngrow *= 2; }
    m_gslevel.emplace_back(this,gshop,geom[0],EB2::max_grid_size,finest_ngrow,
                           extend_domain_face,num_coarsen_opt);
    m_geom.push_back(geom[0]);
    m_domain.push_back(geom[0].Domain());
    m_ngrow.push_back(finest_ngrow);
    for (int lev = 1; lev < int(geom.size()); ++lev) {
        m_gslevel.emplace_back(this,EB2::max_grid_size,geom[lev],m_gslevel[lev-1],ratios[lev-1]);
        if (!m_gslevel.back().isOK()) {
            amrex::Abort("EB2 directional coarsening failed at hierarchy level "+std::to_string(lev)+
                " (finest=0): the coarse geometry is not single-valued or the grids are not aligned");
        }
        m_geom.push_back(geom[lev]);
        m_domain.push_back(geom[lev].Domain());
        m_ngrow.push_back(m_gslevel.back().nGrowVect().min());
    }
}


template <typename G>
const Level&
IndexSpaceImp<G>::getLevel (const Geometry& geom) const
{
    auto it = std::find(std::begin(m_domain), std::end(m_domain), geom.Domain());
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(it != m_domain.end(),
                                     "IndexSpaceImp::getLevel: geometry domain not found");
    int i = std::distance(m_domain.begin(), it);
    return m_gslevel[i];
}

template <typename G>
const Geometry&
IndexSpaceImp<G>::getGeometry (const Box& dom) const
{
    auto it = std::find(std::begin(m_domain), std::end(m_domain), dom);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(it != m_domain.end(),
                                     "IndexSpaceImp::getGeometry: geometry domain not found");
    int i = std::distance(m_domain.begin(), it);
    return m_geom[i];
}

template <typename G>
void
IndexSpaceImp<G>::addFineLevels (int num_new_fine_levels)
{
    if (num_new_fine_levels <= 0) { return; }

    if (m_num_coarsen_opt > 0) {
        m_num_coarsen_opt += num_new_fine_levels;
    }

    IndexSpaceImp<G> fine_isp(m_gshop, amrex::refine(m_geom[0], 1<<num_new_fine_levels),
                              num_new_fine_levels-1, num_new_fine_levels-1,
                              m_ngrow[0], m_build_coarse_level_by_coarsening,
                              m_extend_domain_face, m_num_coarsen_opt);

    fine_isp.m_gslevel.reserve(m_domain.size()+num_new_fine_levels);
    for (int i = 0; i < m_domain.size(); ++i) {
        fine_isp.m_gslevel.emplace_back(std::move(m_gslevel[i]));
    }
    std::swap(fine_isp.m_gslevel, m_gslevel);

    m_geom.insert(m_geom.begin(), fine_isp.m_geom.begin(), fine_isp.m_geom.end());
    m_domain.insert(m_domain.begin(), fine_isp.m_domain.begin(), fine_isp.m_domain.end());
    m_ngrow.insert(m_ngrow.begin(), fine_isp.m_ngrow.begin(), fine_isp.m_ngrow.end());
}

template <typename G>
void
IndexSpaceImp<G>::addRegularCoarseLevels (int num_new_coarse_levels)
{
    if (num_new_coarse_levels <= 0) { return; }

    auto nlevs_old = int(m_gslevel.size());
    int nlevs_new = nlevs_old + num_new_coarse_levels;

    Vector<GShopLevel<G>> new_gslevel;
    new_gslevel.reserve(nlevs_new);

    Vector<Geometry> new_geom;
    new_geom.reserve(nlevs_new);

    Vector<Box> new_domain;
    new_domain.reserve(nlevs_new);

    Vector<int> new_ngrow;
    new_ngrow.reserve(nlevs_new);

    for (int ilev = 0; ilev < num_new_coarse_levels; ++ilev) {
        int rr = 1 << (num_new_coarse_levels-ilev); // 2^(num_new_coarse_levels-ilev)
        new_geom.push_back(amrex::coarsen(m_geom[0], rr));
        new_domain.push_back(new_geom.back().Domain());
        new_ngrow.push_back(m_ngrow[0]);
        new_gslevel.push_back(GShopLevel<G>::makeAllRegular(this, new_geom.back()));
    }

    for (int ilev = 0; ilev < nlevs_old; ++ilev) {
        new_gslevel.emplace_back(std::move(m_gslevel[ilev]));
        new_geom.push_back  (m_geom  [ilev]);
        new_domain.push_back(m_domain[ilev]);
        new_ngrow.push_back (m_ngrow [ilev]);
    }

    std::swap(new_gslevel, m_gslevel);
    std::swap(new_geom   , m_geom);
    std::swap(new_domain , m_domain);
    std::swap(new_ngrow  , m_ngrow);

    for (int ilev = num_new_coarse_levels-1; ilev >= 0; --ilev) {
        m_gslevel[ilev].buildCutCellMask(m_gslevel[ilev+1]);
    }
}
