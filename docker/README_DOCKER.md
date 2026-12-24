# REFINA in Docker
**Written 24/12/2026 on machines without Docker; the image is built and tested by the `docker` job of `.github/workflows/ci.yml` on every push. Until that job has passed, do not claim it builds.**

CPU only (graph cut), no network at runtime. Python 3.12; versions from `requirements-lock.txt`.

Build, test (`pytest -q`), run `--help` and print the image size; exits non-zero on any failure:

    docker/build_and_test.sh

Run on one tifxyz and one m7 field, with the working folder mounted at `/data`:

    docker run --rm --user "$(id -u):$(id -g)" -v "$PWD:/data" refina:local \
        --tifxyz /data/in/w041 --m7 /data/m7.zarr --out /data/out --cap 1.0 --labels=-5:5:0.5

Output: a tifxyz with the same grid, plus `refina_summary.json`, in `/data/out`.
`--solver mbk` needs the C++ extension; check: `docker run --rm --entrypoint python refina:local -c "import refina._mbk_ext"`.
