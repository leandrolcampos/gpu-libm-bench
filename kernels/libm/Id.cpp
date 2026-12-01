//===----------------------------------------------------------------------===//
// Copyright 2026 Leandro Lacerda Campos
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//===----------------------------------------------------------------------===//
//
// Kernel entry points for the double identity.
//
//===----------------------------------------------------------------------===//

extern "C" inline double gpu_libm_bench_id(double X) { return X; }

#define LIBM_FUNCTION_NAME id
#define LIBM_FUNCTION_SYMBOL gpu_libm_bench_id
#define LIBM_FUNCTION_ARG_TYPE double
#define LIBM_FUNCTION_RETURN_TYPE double

#include "IdentityKernels.inc" // IWYU pragma: keep
