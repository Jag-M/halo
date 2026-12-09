# The demo as a HuggingFace Space (Docker, free CPU): a static page and the benchmark's checker behind it.
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*
RUN useradd -m -u 1000 user
USER user
WORKDIR /home/user/app
COPY --chown=user . .
ENV RTLBENCH_TOOLS=/home/user/tools
# prebuilt Yosys, ABC, rIC3 and the Sky130 library (about 2.5 GB unpacked); nothing is compiled
RUN mkdir -p "$RTLBENCH_TOOLS" && bash setup.sh
EXPOSE 7860
CMD ["python", "server.py", "7860"]
