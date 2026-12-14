# AI-Based Travel Itinerary Planner

An AI-powered travel itinerary planning system that generates personalized multi-day travel plans based on the user's destination, trip duration, and travel preferences.

The application combines Machine Learning techniques, clustering algorithms, geographical distance calculations, and OpenAI APIs to recommend attractions and organize them into daily travel schedules.

## Features

- **Destination-Based Attraction Search:** Fetches tourist attractions based on the selected destination.
- **AI-Based Attraction Classification:** Uses OpenAI GPT to classify attractions into categories such as Sightseeing, Iconic Landmarks, Adventure & Outdoors, Art & Museums, Culture & Heritage, and Family Fun.
- **Personalized Attraction Ranking:** Uses TF-IDF and cosine similarity to match attraction categories with user preferences.
- **Popularity-Based Ranking:** Considers attraction ratings and review counts when calculating attraction scores.
- **Location-Based Grouping:** Uses geographical coordinates and distance calculations to organize nearby attractions.
- **K-Means Clustering:** Groups attractions using latitude, longitude, and preference similarity to organize attractions across trip days.
- **AI-Generated Descriptions:** Generates trip summaries, daily descriptions, and individual attraction descriptions using OpenAI.
- **Google Maps Integration:** Generates direction links between selected attractions.
- **AI Itinerary Fallback:** Uses GPT-4o-mini to generate an itinerary when the attraction API does not return enough attractions.
- **Attraction Images:** Retrieves attraction images through the Travelfika Unsplash API.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Backend | Flask |
| Machine Learning | Scikit-learn |
| Text Processing | TF-IDF, Cosine Similarity, NLTK |
| Clustering | K-Means, DBSCAN |
| Generative AI | OpenAI GPT-3.5-turbo, GPT-4o-mini |
| Geolocation | Geopy |
| Data Processing | Pandas, NumPy |
| API Integration | Requests, Google Places API, Travel Attraction API |
| Image Integration | Unsplash API |

## How It Works

### 1. Destination Selection
The application retrieves destination information and identifies the destination ID required to fetch attractions.

### 2. Attraction Retrieval
Tourist attractions are fetched from an external travel API. The application collects information such as attraction names, categories, ratings, reviews, coordinates, and image URLs.

### 3. Attraction Classification
OpenAI GPT classifies attractions into predefined travel categories.

### 4. Preference-Based Ranking
TF-IDF converts attraction categories into numerical representations. Cosine similarity measures how closely each attraction category matches the user's selected preference.

Attractions are also scored using popularity information derived from review counts and ratings.

### 5. Attraction Grouping
K-Means clustering groups attractions using geographical coordinates and preference similarity. The resulting groups are used to assign attractions to individual trip days.

### 6. Itinerary Generation
OpenAI generates descriptions for selected attractions, daily travel summaries, and an overall trip summary.

### 7. Google Maps Integration
Google Maps direction URLs are generated using attraction latitude and longitude.

### 8. Fallback Itinerary Generation
When the attraction API provides insufficient attractions, GPT-4o-mini generates a structured itinerary in JSON format. Attraction images are then retrieved through the image API.

## Installation

### Prerequisites

- Python 3.9+
- OpenAI API key
- Access to the required travel attraction API
- Google Places API credentials if using restaurant search

### Clone the Repository

```bash
git clone <your-repository-url>
cd <your-project-folder>
```

### Install Dependencies

```bash
pip install pandas numpy scikit-learn nltk requests openai python-decouple flask geopy
```

### Download NLTK Resources

```python
import nltk

nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
```

### Environment Configuration

Create a `.env` file and configure the credentials and API endpoints required by the application.

```env
openai=your_openai_api_key
ATTRACTIONS_CODE=your_attraction_destination_endpoint
destinations_attraction=your_attraction_search_endpoint
google_key=your_google_places_api_key
google_api=your_google_places_api_endpoint
```

Keep API keys and credentials private. Do not commit the `.env` file to GitHub.

## Machine Learning Concepts Used

- **TF-IDF:** Converts attraction category text into numerical feature vectors.
- **Cosine Similarity:** Measures similarity between user preferences and attraction categories.
- **K-Means Clustering:** Groups attractions using geographical and preference-related features.
- **DBSCAN:** An additional clustering approach implemented for grouping attractions using a combined distance matrix.
- **Geographical Distance:** Uses geodesic distance calculations to identify nearby attractions.

## Generative AI Usage

OpenAI models are used for:

- Classifying tourist attractions.
- Generating attraction descriptions.
- Creating daily itinerary summaries.
- Generating overall trip summaries.
- Producing fallback travel itineraries in structured JSON format.

## Use Cases

- Personalized holiday planning.
- Multi-day sightseeing itineraries.
- Preference-based attraction recommendations.
- Location-aware attraction grouping.
- Automated travel content generation.

## Author

Developed as an AI/ML travel planning project using Python, Machine Learning, NLP, Generative AI, and external API integrations.
