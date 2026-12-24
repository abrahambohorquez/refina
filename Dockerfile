# REFINA: CPU-only graph-cut (Ishikawa min-cut) refinement of tifxyz surfaces. No GPU, no network at runtime.
FROM python:3.12-slim

# g++ is needed only to build the optional refina._mbk_ext extension (--solver mbk).
# Without it the install still works and only --solver mbk is lost. pybind11 is fetched at build time by pip.
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

# numba caches compiled code; the installed tree may not be writable, so point it at a world-writable directory (works with any --user).
ENV NUMBA_CACHE_DIR=/tmp/numba_cache \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

RUN useradd --create-home --shell /usr/sbin/nologin refina

WORKDIR /app
COPY pyproject.toml setup.py MANIFEST.in README.md LICENSE requirements-lock.txt ./
COPY refina ./refina
COPY tests ./tests

# Editable install so that tests (which put /app on sys.path) and the CLI use the same tree and the same built extension.
RUN pip install -c requirements-lock.txt -e ".[test]" \
    && mkdir -p /tmp/numba_cache && chmod 1777 /tmp/numba_cache \
    && chown -R refina:refina /app

USER refina

# Mount data at /data, e.g.  docker run --rm -v "$PWD:/data" refina --tifxyz /data/in --m7 /data/m7.zarr --out /data/out
ENTRYPOINT ["refina"]
CMD ["--help"]
