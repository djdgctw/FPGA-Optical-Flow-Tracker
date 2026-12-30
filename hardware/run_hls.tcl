set src [file dirname [file normalize [info script]]]
set out [file normalize "$src/../build"]
file mkdir $out
cd $out
open_project -reset gaussian
set_top lk_coeff_triple
add_files $src/src/lk_coeff_triple.cpp
open_solution -flow_target vitis solution
set_part xck26-sfvc784-2LV-c
create_clock -period 299.997000MHz -name default
config_dataflow -strict_mode warning
config_rtl -deadlock_detection sim
config_interface -m_axi_conservative_mode=1
config_interface -m_axi_addr64
config_interface -m_axi_auto_max_ports=0
csynth_design
export_design -format xo -output $out/lk_coeff_triple.xo
close_project
exit
