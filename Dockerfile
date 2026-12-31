FROM python:3.14-slim

WORKDIR /rembg

RUN pip install --upgrade pip && \
    pip install uv

RUN apt-get update && apt-get install -y curl git && apt-get clean && rm -rf /var/lib/apt/lists/*

COPY . .

RUN uv pip install --system --no-cache ".[cpu,cli]"

RUN rembg d bria-rmbg

# Compile pymatting's numba functions into the image for alpha matting.
RUN python -c "import pymatting"

EXPOSE 7000
ENTRYPOINT ["rembg"]
CMD ["--help"]
