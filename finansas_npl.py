import nltk
from nltk.sentiment import SentimentIntensityAnalyzer
from nltk.tokenize import word_tokenize, sent_tokenize
from scipy.stats import pearsonr
import pandas as pd

# Descargar los recursos necesarios de NLTK (solo la primera vez)
try:
    nltk.data.find("sentiment/vader_lexicon.zip")
except LookupError:
    nltk.download("vader_lexicon")
try:
    nltk.data.find("tokenizers/punkt.zip")
except LookupError:
    nltk.download("punkt")


def analyze_financial_text(text_data):
    # Inicializar el analizador de sentimiento VADER
    sia = SentimentIntensityAnalyzer()

    # Tokenización de oraciones y palabras
    sentences = sent_tokenize(text_data)
    words = word_tokenize(text_data)

    print("\n--- Análisis de Sentimiento de Reportes Financieros ---")
    sentiment_scores = []
    for i, sentence in enumerate(sentences):
        vs = sia.polarity_scores(sentence)
        sentiment_scores.append(vs["compound"])
        print(f"Oración {i + 1}: {sentence}")
        print(f"  Puntuación de Sentimiento: {vs}")

    # Calcular el sentimiento promedio
    avg_sentiment = sum(sentiment_scores) / len(sentiment_scores) if sentiment_scores else 0
    print(f"\nSentimiento Compuesto Promedio del Texto: {avg_sentiment:.2f}")

    # Ejemplo de correlación (requiere datos numéricos y de sentimiento)
    # Para este ejemplo, simularemos una correlación con datos de ganancia si estuvieran disponibles
    # En un escenario real, se correlacionaría el sentimiento con métricas financieras reales del DF
    print("\n--- Correlación (Ejemplo con datos simulados) ---")
    # Si tuviéramos un DataFrame con ganancias asociadas a cada reporte, podríamos hacer esto:
    # df_reports = pd.DataFrame({"sentimiento": sentiment_scores, "ganancia": [ganancia_real_1, ganancia_real_2, ...])
    # correlation, _ = pearsonr(df_reports["sentimiento"], df_reports["ganancia"])
    # print(f"Correlación entre Sentimiento y Ganancia: {correlation:.2f}")
    print("Para una correlación real, se necesitarían datos numéricos asociados a cada segmento de texto analizado.")

    return avg_sentiment


if __name__ == "__main__":
    # Este es el texto de ejemplo que proporcionaste en el archivo pasted_content.txt
    # En un escenario real, este texto provendría de los reportes financieros.
    sample_financial_text = """
    El mercado mostró una fuerte recuperación en el último trimestre, impulsado por el crecimiento en el sector tecnológico. 
    Sin embargo, persisten las preocupaciones sobre la inflación y las tasas de interés, lo que podría afectar la confianza de los inversores. 
    Nuestras proyecciones de ganancias son optimistas, pero se requiere cautela debido a la volatilidad global.
    """

    print("\n--- Analizando el texto de ejemplo ---")
    analyze_financial_text(sample_financial_text)

    # Si quisieras analizar el texto de un archivo:
    # with open("reporte_financiero.txt", "r", encoding="utf-8") as f:
    #     report_text = f.read()
    # analyze_financial_text(report_text)