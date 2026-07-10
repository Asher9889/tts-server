from app.providers.indic_parler_provider import (
    IndicParlerProvider,
)

provider = IndicParlerProvider()

for chunk in provider.stream(
    "आज मौसम साफ रहेगा।"
):

    print(type(chunk))
    print(len(chunk))