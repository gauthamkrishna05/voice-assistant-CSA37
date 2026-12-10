FROM node:24-slim

WORKDIR /app

# Copy package manifests first for layer caching
COPY backend/package*.json ./backend/
COPY frontend/package*.json ./frontend/

RUN npm install --prefix backend --omit=dev && npm install --prefix frontend

# Copy application source
COPY backend ./backend
COPY frontend ./frontend

# Build React + Vite production bundle
RUN npm run build --prefix frontend

ENV NODE_ENV=production
ENV PORT=5000
ENV DB_PATH=/app/backend/data/voicetest.db

EXPOSE 5000

CMD ["node", "backend/src/server.js"]
