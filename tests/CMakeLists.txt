# Unit tests: one executable per area, all registered with CTest. No external test framework
# is required; tests/test_util.h provides a tiny CHECK/RUN_TEST harness.
function(llm_add_test name)
  add_executable(${name} ${name}.cpp)
  target_link_libraries(${name} PRIVATE llmcore)
  target_include_directories(${name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/src)
  target_compile_options(${name} PRIVATE ${LLM_WARN_FLAGS} ${LLM_OPT_FLAGS})
  add_test(NAME ${name} COMMAND ${name})
  # tests print `SKIPPED: ...` when optional input files are missing; ctest then lists the test as skipped instead of silently passing
  set_tests_properties(${name} PROPERTIES SKIP_REGULAR_EXPRESSION "SKIPPED:")
endfunction()

llm_add_test(test_gguf)
llm_add_test(test_tokenizer)
llm_add_test(test_kernels)
llm_add_test(test_threadpool)
llm_add_test(test_engine)
llm_add_test(test_sampler)
