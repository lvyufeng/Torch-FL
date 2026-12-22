# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

# Locate the build resources without importing Triton, torch or a device backend.
function(torch_fl_add_flagattention target)
  set(fa2 "$ENV{FLAGOS_NVIDIA_FA2_PYTORCH_SOURCE}")
  set(fa3 "$ENV{FLAGOS_NVIDIA_FA3_SOURCE}")
  if(fa2 STREQUAL "" AND fa3 STREQUAL "")
    return()
  endif()
  if(NOT "$ENV{FLAGOS_FLAGATTENTION_SOURCE}" STREQUAL "")
    set(provider "$ENV{FLAGOS_FLAGATTENTION_SOURCE}/src/flag_attn/native_host")
  else()
    execute_process(
      COMMAND "${PYTHON_EXECUTABLE}" -B -c
        "import importlib.util, pathlib; s = importlib.util.find_spec('flag_attn'); print(pathlib.Path(s.origin).parent / 'native_host' if s and s.origin else '')"
      OUTPUT_VARIABLE provider OUTPUT_STRIP_TRAILING_WHITESPACE
      COMMAND_ERROR_IS_FATAL ANY)
  endif()
  foreach(version IN ITEMS fa2 fa3)
    if("${${version}}" STREQUAL "")
      continue()
    endif()
    if(NOT provider OR NOT EXISTS "${provider}/nvidia_${version}.cmake")
      message(FATAL_ERROR "Install FlagAttention with Native Host ${version} support or set FLAGOS_FLAGATTENTION_SOURCE to its checkout")
    endif()
    include("${provider}/nvidia_${version}.cmake")
  endforeach()
  set(host_include "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../csrc/include")
  if(NOT fa2 STREQUAL "")
    flag_attn_add_fa2("${target}" "${fa2}" "${host_include}")
    set_property(SOURCE aten/sdp_choice_stub.cc APPEND PROPERTY COMPILE_DEFINITIONS FLAGOS_HAVE_NVIDIA_FA2=1)
  endif()
  if(NOT fa3 STREQUAL "")
    flag_attn_add_fa3("${target}" "${fa3}" "${host_include}")
  endif()
endfunction()
