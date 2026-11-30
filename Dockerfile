
# TODO 1 : Image Python légère
FROM python:3.11-slim

# Définir le dossier de travail
WORKDIR /app

# Copier les dépendances
COPY requirements.txt .

# TODO 2 : Installer les dépendances
RUN pip install --no-cache-dir -r requirements.txt

# Copier le code de l'API
COPY api.py .

# Copier les fichiers du modèle ML
COPY model.joblib expected_columns.joblib best_run.json ./

# Argument de version au moment du build
ARG APP_VERSION=dev

# TODO 3 : Variable d'environnement
ENV APP_VERSION=${APP_VERSION}

# TODO 4 : Exposer le port de l'API
EXPOSE 8000

# TODO 5 : Démarrer l'API FastAPI avec Uvicorn
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
