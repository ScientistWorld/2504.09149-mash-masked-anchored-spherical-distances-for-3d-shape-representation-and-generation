#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Update the storage estimate below as you add downloads.
#
# Estimated total download size: 0 GB
# Estimated disk usage after extraction: <1 MB before generated experiment outputs
#
# This paper's scaled benchmark is procedural, so the script only prepares
# local data directories and performs no network fetches.

set -e

cd /home/user

mkdir -p data/downloads data/generated
echo "No external downloads are required for the procedural reconstruction benchmark."
