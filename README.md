# CurveLab

This is the self-contained Render deployment package for CurveLab. Render builds the Python application and C++ pybind11 extension from the included Dockerfile.

Create a Render Blueprint from this repository, or create a Docker Web Service using the root Dockerfile. The included Blueprint selects the Free plan and checks `/health`.

For local Docker testing, build this directory with `docker build -t curvelab .` and run `docker run --rm -e PORT=10000 -p 10000:10000 curvelab`.

The hosted demo limits expensive neural-network configurations and runs at most two experiments concurrently.
