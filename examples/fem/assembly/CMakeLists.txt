add_executable(tet_p1_mass_matrix tet_p1_mass_matrix.cpp)
target_link_libraries(tet_p1_mass_matrix PRIVATE litepgo::fem litepgo::warnings)

add_executable(hex_q1_mass_matrix hex_q1_mass_matrix.cpp)
target_link_libraries(hex_q1_mass_matrix PRIVATE litepgo::fem litepgo::warnings)

add_executable(hex_hermite_mass_matrix hex_hermite_mass_matrix.cpp)
target_link_libraries(hex_hermite_mass_matrix PRIVATE litepgo::fem litepgo::warnings)

add_executable(shell_mass_matrix shell_mass_matrix.cpp)
target_link_libraries(shell_mass_matrix PRIVATE litepgo::fem litepgo::warnings)
