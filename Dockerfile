# The simulated exchange. It copies only the code it needs, so .env and the bot's data stay out.
FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y gcc && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY scripts/simulator ./scripts/simulator

EXPOSE 8000
CMD ["python", "scripts/simulator/run_interface.py"]
