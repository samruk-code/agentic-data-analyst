FROM python:3.12-slim@sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76

COPY requirements.txt /tmp/
RUN pip install --no-cache-dir --require-hashes -r /tmp/requirements.txt && rm /tmp/requirements.txt
# The font cache is slow to build, and the file system is read-only later on.
RUN MPLCONFIGDIR=/opt/matplotlib python -c "import matplotlib.font_manager"

COPY _python_child.py frames.py /app/
ENV MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HOME=/tmp
USER 65534:65534
WORKDIR /tmp
ENTRYPOINT ["python", "-I", "-X", "utf8", "/app/_python_child.py"]
