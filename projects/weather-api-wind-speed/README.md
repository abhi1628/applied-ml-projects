# Wind Speed Across Indian Cities

Collect current wind speed and direction for ten Indian cities from the OpenWeatherMap API into a pandas DataFrame, and fit a small model of wind speed against latitude and longitude.

Notebook: [weather_api_wind_speed.ipynb](weather_api_wind_speed.ipynb)

## What it shows

- Calling a REST API with `requests`, handling missing fields and errors per city, and building a DataFrame from JSON.
- A random forest fit on the result. With ten rows (three in the test set) the reported R² of 0.32 is an illustration of the workflow, not a usable model. A real version would collect hourly readings over weeks for many locations and add elevation, distance to the coast and time of day.

The outputs in the notebook are from the original run and were not regenerated, because that needs a live API key and the weather has changed since.

## Run

Get a free key at <https://openweathermap.org/api>, then:

```
export OWM_API_KEY=your_key_here      # Windows: set OWM_API_KEY=your_key_here
jupyter lab weather_api_wind_speed.ipynb
```

The key is read from the environment and is never written to the notebook.
