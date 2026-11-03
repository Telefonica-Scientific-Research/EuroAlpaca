#!/usr/bin/env bash
# © 2026 Telefónica Innovación Digital S.L.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Canonical 50-language EuroAlpaca target set. These are pipeline/NLLB tags;
# the publication uses ISO `no`, `nn`, and `oc` for `nob`, `nno`, and `oci`.
EUROALPACA_LANGS=(
  ast bg bs ca cs cy da de el es et eu fi fo fr fur ga gd gl hr hu is it ka lb
  lij lmo lt ltg lv mk mt nl nno nob oci pl pt ro ru sc scn sk sl sq sr sv szl
  uk vec
)
