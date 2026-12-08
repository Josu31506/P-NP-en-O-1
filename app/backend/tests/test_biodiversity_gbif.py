import json
from datetime import datetime, timezone

import numpy as np
import pytest

from andesguardian.biodiversity import gbif


class Response:
    def __init__(self, payload): self.payload = payload
    def raise_for_status(self): pass
    def json(self): return self.payload


class FakeGBIF:
    def __init__(self, occurrence): self.occurrence = occurrence
    def get(self, url, params, timeout):
        if url.endswith("/species/match"):
            return Response({"usageKey":42,"scientificName":"Puya raimondii Harms","canonicalName":"Puya raimondii","rank":"SPECIES","status":"ACCEPTED","family":"Bromeliaceae"})
        if params.get("limit") == 0:
            return Response({"count":1,"results":[]})
        return Response({"count":1,"results":[self.occurrence],"endOfRecords":True})


def _static(path):
    np.savez(path, dem=np.zeros((70,35)), wrf_lats=np.linspace(-10,-8,70), wrf_lons=np.linspace(-78.5,-77.5,35), gfs_lats=np.linspace(-11,-7,17), gfs_lons=np.linspace(-79,-76,13), vars=np.array(["RH","T","U","V"]))
    return -10 + 35 * (2/69), -78.5 + 18 * (1/34)


def test_gbif_cache_sanitizes_coordinates_and_assigns_only_if_uncertainty_fits(tmp_path, monkeypatch):
    monkeypatch.setattr(gbif,"SPECIES",[gbif.SPECIES[0]])
    lat,lon=_static(tmp_path/"static.npz")
    occurrence={"key":123,"acceptedTaxonKey":42,"taxonKey":42,"occurrenceStatus":"DETECTED","license":"http://creativecommons.org/licenses/by/4.0/legalcode","establishmentMeans":"NATIVE","geodeticDatum":"WGS84","eventDate":"2025-01-02","decimalLatitude":lat,"decimalLongitude":lon,"coordinateUncertaintyInMeters":100,"datasetKey":"dataset-1","basisOfRecord":"HUMAN_OBSERVATION","issues":[]}
    cache=tmp_path/"cache"; out=tmp_path/"out"
    result=gbif.update_occurrences(tmp_path/"static.npz",out,cache,session=FakeGBIF(occurrence))
    item=result["occurrences"][0]
    assert item["gfsCellIndex"] is not None and item["wrfCellIndex"] is not None
    assert item["publicCoordinates"] is False
    serialized=(out/"occurrences.json").read_text()
    assert str(lat) not in serialized and str(lon) not in serialized
    cached_count=len(list(cache.glob("*.json")))
    second=gbif.update_occurrences(tmp_path/"static.npz",out,cache,session=FakeGBIF(occurrence))
    assert second["metadata"]["cacheHits"]==cached_count


def test_gbif_unknown_uncertainty_is_not_assigned_or_published(tmp_path, monkeypatch):
    monkeypatch.setattr(gbif,"SPECIES",[gbif.SPECIES[0]])
    lat,lon=_static(tmp_path/"static.npz")
    occurrence={"key":124,"acceptedTaxonKey":42,"occurrenceStatus":"DETECTED","license":"http://creativecommons.org/licenses/by/4.0/legalcode","eventDate":"2020-01-01","decimalLatitude":lat,"decimalLongitude":lon,"coordinateUncertaintyInMeters":None,"datasetKey":"d","basisOfRecord":"PRESERVED_SPECIMEN"}
    result=gbif.update_occurrences(tmp_path/"static.npz",tmp_path/"out",tmp_path/"cache",session=FakeGBIF(occurrence))
    assert result["occurrences"]==[]
    assert result["metadata"]["rejectedCounts"]["unknown-coordinate-uncertainty"]==1


def test_exposure_is_bound_to_matching_gfs_and_manifest_hashes(tmp_path):
    live=tmp_path/"live";bio=live/"biodiversity";live.mkdir()
    forecast={"metadata":{"schemaVersion":"1","forecastId":"real-gfs-1","source":"Open-Meteo","resolution":"gfs","simulated":False,"units":{"temperature":"K","humidity":"%","u":"m/s","v":"m/s"},"validTimes":["2026-12-06T00:00:00Z","2026-12-06T01:00:00Z"],"variableOrder":["temperature","humidity","u","v"],"dimensions":{"rows":17,"columns":13},"geometry":"verified","crs":"EPSG:4326"},"grid":{"cells":[{"id":f"gfs-{i}","center":[-78,-9],"boundary":[[-78.1,-9.1],[-77.9,-9.1],[-77.9,-8.9],[-78.1,-8.9],[-78.1,-9.1]]} for i in range(221)]},"values":[[[293.15,40,1,2] for _ in range(221)],[[303.15,20,2,3] for _ in range(221)]]}
    gfs=live/"gfs.json";gfs.write_text(json.dumps(forecast),encoding="utf8")
    (live/"manifest.json").write_text(json.dumps({"datasetId":"real-gfs-1","files":{},"availability":{"biodiversityExposure":{"status":"unavailable"}}}),encoding="utf8")
    occ={"metadata":{"acquiredAt":"2026-12-06T00:00:00Z","rawCounts":{"puya-raimondii":2},"retainedRecords":2,"rejectedCounts":{}},"occurrences":[{"recordId":"one","speciesId":"puya-raimondii","scientificName":"Puya raimondii","eventDate":"2025-01-01","coordinateUncertaintyMeters":100,"datasetKey":"d","license":"CC-BY","basisOfRecord":"HUMAN_OBSERVATION","gfsCellIndex":0,"wrfCellIndex":0,"publicCoordinates":False},{"recordId":"two","speciesId":"puya-raimondii","scientificName":"Puya raimondii","eventDate":"2024-01-01","coordinateUncertaintyMeters":200,"datasetKey":"d","license":"CC-BY","basisOfRecord":"HUMAN_OBSERVATION","gfsCellIndex":0,"wrfCellIndex":0,"publicCoordinates":False}]}
    result=gbif.export_exposure(occ,gfs,bio)
    assert result["exposure"]["metadata"]["status"]=="available"
    assert result["exposure"]["metadata"]["forecastId"]=="real-gfs-1"
    assert result["exposure"]["sectors"][0]["recordCount"]==2
    main=json.loads((live/"manifest.json").read_text(encoding="utf8"))
    assert main["availability"]["biodiversityExposure"]["forecastId"]==main["datasetId"]
    for name,digest in result["manifest"]["files"].items():
        import hashlib
        assert hashlib.sha256((bio/name).read_bytes()).hexdigest()==digest
    before=(bio/"exposure.json").read_bytes()
    (live/"manifest.json").write_text(json.dumps({"datasetId":"stale-forecast","files":{},"availability":{}}),encoding="utf8")
    with pytest.raises(ValueError,match="forecast ID does not match"):
        gbif.export_exposure(occ,gfs,bio)
    assert (bio/"exposure.json").read_bytes()==before
