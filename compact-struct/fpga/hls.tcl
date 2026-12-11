open_project -reset sieve_prj
set_top compact_sieve
add_files src/sieve.cpp
add_files -tb test/tb_sieve.cpp
open_solution -reset solution
set_part {xcu50-fsvh2104-2LV-e}
create_clock -period 5 -name default
csynth_design
exit
