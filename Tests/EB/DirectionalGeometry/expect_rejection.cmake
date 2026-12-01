execute_process(COMMAND "${EXECUTABLE}" test.reject_edge=1
    RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE error)
set(log "${output}${error}")
if("${result}" STREQUAL "0")
    message(FATAL_ERROR "无法表示的粗边双切被接受")
endif()
foreach(expected IN ITEMS "ratio=" "coarse_cell=" "physical_bounds="
        "reason=multiple crossings on a coarse edge" "hierarchy level 1")
    string(FIND "${log}" "${expected}" found)
    if(found EQUAL -1)
        message(FATAL_ERROR "失败未提供所需定位信息 ${expected}: ${result}\n${log}")
    endif()
endforeach()
message(STATUS "已确认粗边双切被拒绝，并报告比例、单元、物理坐标及层级")
