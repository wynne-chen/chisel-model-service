# YOLOv11l multi-model iteration

FROM registry.access.redhat.com/ubi9-minimal:latest AS base

# glibc-langpack-en is needed to set locale to en_US and disable warning about it
# findutils - find command is needed for fix-permissions script
ARG STANDARD_PKGS="python3.12 glibc-langpack-en findutils"
ARG RUNTIME_DEP_PKGS="glib2 mesa-libGL libgomp"
ARG BUILD_PKGS="python3.12-pip python3.12-devel gcc glibc-devel"

FROM base AS dependencies

# Taken from https://github.com/sclorg/s2i-python-container/blob/master/3.12-minimal/Dockerfile.rhel9
ENV PYTHON_VERSION=3.12 \
    PYTHONUNBUFFERED=1 \
    PYTHONIOENCODING=UTF-8 \
    LC_ALL=en_US.UTF-8 \
    LANG=en_US.UTF-8 \
    PIP_NO_CACHE_DIR=off \
    APP_ROOT=/opt/app-root 

# Install Packages
RUN microdnf -y --setopt=tsflags=nodocs --setopt=install_weak_deps=0 install \
    ${STANDARD_PKGS} ${RUNTIME_DEP_PKGS} ${BUILD_PKGS} && \
    microdnf -y clean all --enablerepo='*'

WORKDIR ${APP_ROOT}

# Update pip and install poetry
RUN python3.12 -m pip install --upgrade pip && \
    python3.12 -m pip install poetry

ENV POETRY_NO_INTERACTION=1 \
    POETRY_VIRTUALENVS_IN_PROJECT=1 \
    POETRY_VIRTUALENVS_CREATE=1 \
    POETRY_CACHE_DIR=/tmp/poetry_cache


COPY pyproject.toml ./

RUN poetry install --without dev --no-root && rm -rf $POETRY_CACHE_DIR

FROM base AS image 

# Taken from https://github.com/sclorg/s2i-python-container/blob/master/3.12-minimal/Dockerfile.rhel9
ENV PYTHON_VERSION=3.12 \
    PYTHONUNBUFFERED=1 \
    PYTHONIOENCODING=UTF-8 \
    LC_ALL=en_US.UTF-8 \
    LANG=en_US.UTF-8 \
    PIP_NO_CACHE_DIR=off \
    APP_ROOT=/opt/app-root 

# /opt/app-root/.venv/bin - the main venv
ENV VIRTUAL_ENV=$APP_ROOT/.venv \ 
    PATH=$APP_ROOT/.venv/bin:$PATH \
    PYTHONPATH=$APP_ROOT

# Install Packages
RUN microdnf -y --setopt=tsflags=nodocs --setopt=install_weak_deps=0 install \
    ${STANDARD_PKGS} ${RUNTIME_DEP_PKGS} && \
    microdnf -y clean all --enablerepo='*'

WORKDIR ${APP_ROOT}
COPY --from=dependencies ${VIRTUAL_ENV} ${VIRTUAL_ENV}

# COPY the application code
COPY server.py ./

RUN mkdir -p ${APP_ROOT}/models

# Application specific ENV
# MODELS_DIR can be overridden via .env file or docker run -e
ENV MPLCONFIGDIR=/tmp/matplotlib \
    MODELS_DIR=${APP_ROOT}/models \
    OMP_NUM_THREADS=2 \
    MKL_NUM_THREADS=2 \
    ONNXRUNTIME_LOG_SEVERITY_LEVEL=3

# Copy the fix-permissions and rpm-file-permissions scripts (from s2i-python-container)
COPY build-scripts/. /usr/local/bin/
RUN \
    chmod +x /usr/local/bin/fix-permissions && \
    chmod +x /usr/local/bin/rpm-file-permissions

# Set permissions and ownership
RUN \
    chown -R 1001:0 ${APP_ROOT} && \
    fix-permissions ${APP_ROOT} -P && \
    rpm-file-permissions

USER 1001

# Health check using stdlib to avoid extra deps
HEALTHCHECK --interval=30s --timeout=30s --start-period=60s --retries=3 \
    CMD python - <<'PY' || exit 1
import urllib.request, sys
try:
    with urllib.request.urlopen('http://localhost:3000/health', timeout=10) as r:
        sys.exit(0 if r.status == 200 else 1)
except Exception:
    sys.exit(1)
PY

# create bash shell to execute into
# SHELL ["/bin/bash", "-c"]
CMD ["python", "/opt/app-root/server.py"]