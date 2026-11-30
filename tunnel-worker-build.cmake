# An existing MSVC build can have a missing dependency list after a locale change.
# Track the protocol headers directly so neither worker keeps a stale frame limit.
set_property(SOURCE src/program/generate.cpp APPEND PROPERTY OBJECT_DEPENDS
    "${CMAKE_CURRENT_LIST_DIR}/shm_channel.hpp"
    "${CMAKE_CURRENT_LIST_DIR}/strata_tunnel_worker.hpp")
set_property(SOURCE src/core/expert_source.cpp APPEND PROPERTY OBJECT_DEPENDS
    "${CMAKE_CURRENT_LIST_DIR}/strata_lan_experts.hpp")
