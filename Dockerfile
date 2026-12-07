FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir ".[cpu]"
COPY models/*.onnx models/*.npz /app/models/
ENTRYPOINT ["countanyleaves", "--models", "/app/models"]
CMD ["--input", "/data", "--output", "/results"]