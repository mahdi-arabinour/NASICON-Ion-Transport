# External database requirements

The release contains the outputs of the completed bounded audit. The following requirements apply only when reproducing or refreshing the live searches.

## Materials Project

An individual Materials Project API key must be supplied through the `MP_API_KEY` environment variable. The query script does not print or write the key.

The authenticated workflow covers exact/reduced formula queries, chemical-system neighbors, material metadata, stability information where available, and generated-structure matching.

## Public providers

NOMAD, AFLOW, COD, JARVIS/OPTIMADE, and Materials Project OPTIMADE use public endpoints. Their availability and contents may change over time.

OQMD is not included in negative-evidence claims in this release because intermittent HTTP 502 server errors prevented a consistent full audit.
