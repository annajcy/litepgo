add_library(litepgo_solver STATIC
    detail/inertia_energy.cpp
    gauss_newton.cpp
    implicit_euler.cpp
    lbfgs.cpp
    line_search/line_search_policy.cpp
    line_search/armijo_line_search.cpp
    line_search/monotone_line_search.cpp
    newton.cpp
    static_equilibrium_response.cpp
)
add_library(litepgo::solver ALIAS litepgo_solver)
target_link_libraries(litepgo_solver
    PUBLIC litepgo::energy litepgo::dof litepgo::linalg litepgo::common
    PRIVATE litepgo::warnings)

foreach(backend accelerate mkl)
    if(TARGET litepgo::linalg_${backend})
        target_link_libraries(litepgo_solver PUBLIC litepgo::linalg_${backend})
    endif()
endforeach()
