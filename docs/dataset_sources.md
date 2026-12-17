# Dataset Sources and Attribution

## 1. Primary Dataset

**Dataset Name:** The Building Data Genome Project 2 (BDG2)

**Description:**  
BDG2 is a building energy dataset containing hourly meter readings, building metadata, and weather information for non-residential buildings.

The dataset includes:
- 1,636 buildings
- 3,053 energy meters
- 19 sites
- Hourly data covering 2016–2017

## 2. Official Sources

**Official GitHub Repository:**  
https://github.com/buds-lab/building-data-genome-project-2

**Official Zenodo Dataset:**  
https://zenodo.org/records/3887306

The dataset was obtained from the official BDG2 release.

## 3. Local Dataset Files

The downloaded dataset is stored locally in:

`data/raw/bdg2/`

| File | Description | Approximate Size |
|---|---|---:|
| `electricity.csv` | Hourly electricity meter readings | 174.2 MB |
| `metadata.csv` | Building metadata | 272 KB |
| `weather.csv` | Weather observations | 19.5 MB |

These files are original raw dataset files and should not be modified directly.

## 4. Research Reference

Miller, C., Meggers, F., et al. (2020). *The Building Data Genome Project 2, energy meter data from the ASHRAE Great Energy Predictor III competition*. Scientific Data, 7, 368.

DOI: https://doi.org/10.1038/s41597-020-00712-x

This research paper describes the dataset, its structure, and its collection.

## 5. License and Usage Considerations

The dataset's redistribution and licensing permissions have not yet been independently verified.

Therefore:
- Do not assume that the dataset can be redistributed.
- Do not upload the raw CSV files to the project's public GitHub repository.
- Keep the original dataset locally under `data/raw/bdg2/`.
- Preserve attribution to the original dataset authors and sources.
- Review the official Zenodo record and repository terms before redistributing any dataset content.

The project's `.gitignore` excludes `data/raw/` to prevent accidental uploads of the raw dataset.

## 6. Project Usage

The dataset will be used for academic and portfolio-project purposes, subject to its applicable terms.

Planned applications include:
- Electricity consumption analysis.
- Data cleaning and preprocessing.
- Exploratory data analysis.
- Feature engineering.
- Machine learning-based energy consumption forecasting.
- Forecast evaluation and visualization.

Any limitations, assumptions, or changes made during preprocessing will be documented.

