file(SHA256 "${LIB}" LIB_SHA)
file(SHA256 "${PTX}" PTX_SHA)
get_filename_component(DIR "${PTX}" DIRECTORY)
file(WRITE "${DIR}/acoustic_pair.json" "{\"libacoustic_core.so\":\"${LIB_SHA}\",\"optix_acoustic_trace.ptx\":\"${PTX_SHA}\"}\n")
