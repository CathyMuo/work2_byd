#!/usr/bin/env bash
# AS3 part B: sampled continuations for the ten agents without an as2s run. Same modes as scripts/run_as3.sh.
AS3_KIND=as3s exec bash "$(dirname "$0")/run_as3.sh" "$@"
