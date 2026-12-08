from __future__ import annotations

import hashlib
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

API = "https://api.gbif.org/v1"
LICENSES = {
    "http://creativecommons.org/publicdomain/zero/1.0/legalcode",
    "http://creativecommons.org/licenses/by/4.0/legalcode",
}
SPECIES = [
    {"id":"puya-raimondii","name":"Puya raimondii","commonName":"Puya de Raimondi","group":"Plantas · Bromeliaceae","status":"EN","statusScope":"global and Peru; IUCN assessment 2009, national DS 043-2006-AG","statusUrl":"https://powo.science.kew.org/taxon/urn:lsid:ipni.org:names:214666-2/general-information","sourceRefs":["https://doi.org/10.3389/fcosc.2024.1349553","https://powo.science.kew.org/taxon/urn:lsid:ipni.org:names:214666-2/general-information"],"description":"Bromeliácea altoandina emblemática, monocárpica, documentada en Perú y Bolivia.","habitat":"Puna y ecosistemas altoandinos; elevaciones cercanas a 4,000 m reportadas en fuentes citadas.","threats":"Conversión/degradación de hábitat y extracción/uso humano documentados en la revisión de Frontiers.","weatherSensitivity":None},
    {"id":"polylepis-weberbaueri","name":"Polylepis weberbaueri","commonName":"Queñual de Weberbauer","group":"Plantas · Rosaceae","status":"NT","statusScope":"global; assessment cited by WFO/secondary scientific sources; Peruvian category separately reported as VU in regional literature","statusUrl":"https://powo.science.kew.org/taxon/urn:lsid:ipni.org:names:206537-2","sourceRefs":["https://powo.science.kew.org/taxon/urn:lsid:ipni.org:names:206537-2","https://doi.org/10.3897/phytokeys.203.83529","https://doi.org/10.3390/f16060957"],"description":"Árbol altoandino del género Polylepis, asociado a bosques relictos.","habitat":"Bosques montanos y altoandinos de Polylepis.","threats":"Fuego y pastoreo aparecen documentados como presiones sobre bosques Polylepis; no se atribuye sensibilidad fisiológica a un indicador meteorológico.","weatherSensitivity":None},
    {"id":"polylepis-sericea","name":"Polylepis sericea","commonName":"Queñual / coloradito","group":"Plantas · Rosaceae","status":"VU","statusScope":"global IUCN category as surfaced by GBIF/iNaturalist; no national Red List evaluation asserted","statusUrl":"https://www.gbif.org/taxon/785PG","sourceRefs":["https://www.gbif.org/taxon/785PG","https://doi.org/10.3897/phytokeys.203.83529","https://doi.org/10.1127/nova_hedwigia/2021/0612"],"description":"Especie altoandina de Polylepis; fuentes botánicas reportan bosques entre aproximadamente 3,400–4,150 m en Venezuela, por lo que ese rango no se traslada como límite local.","habitat":"Bosques montanos de Polylepis; rango local en el dominio por confirmar con registros verificados.","threats":"Los bosques de Polylepis se encuentran presionados por fuego y pastoreo en literatura regional.","weatherSensitivity":None},
    {"id":"anairetes-alpinus","name":"Anairetes alpinus","commonName":"Torito de pecho cenizo","group":"Aves · Tyrannidae","status":"VU","statusScope":"global; IUCN assessment 12 May 2025","statusUrl":"https://doi.org/10.2305/IUCN.UK.2025-2.RLTS.T22699383A268598581.en","sourceRefs":["https://doi.org/10.2305/IUCN.UK.2025-2.RLTS.T22699383A268598581.en","https://datazone.birdlife.org/species/factsheet/ash-breasted-tit-tyrant-anairetes-alpinus"],"description":"Ave restringida a bosques y matorrales andinos; la evaluación IUCN indica Perú y Bolivia, tendencia poblacional decreciente.","habitat":"Bosque (IUCN); fuentes ornitológicas describen especialización en Polylepis.","threats":"La evaluación IUCN/BirdLife documenta pérdida/degradación de bosque como amenaza; consultar assessment enlazado.","weatherSensitivity":None},
    {"id":"zonotrichia-capensis","name":"Zonotrichia capensis","commonName":"Gorrión de collar rufo","group":"Aves · Passerellidae","status":"LC","statusScope":"global; IUCN assessment 10 February 2020","statusUrl":"https://doi.org/10.2305/IUCN.UK.2020-3.RLTS.T22721079A138471375.en","sourceRefs":["https://doi.org/10.2305/IUCN.UK.2020-3.RLTS.T22721079A138471375.en"],"description":"Ave ampliamente distribuida en América y residente en Perú según IUCN.","habitat":"Sabana, matorral, pastizal y ambientes terrestres modificados según IUCN.","threats":"No se afirma amenaza local específica; categoría LC global.","weatherSensitivity":None},
]


def _get_json(url: str, params: dict, cache: Path, session=requests, retries: int = 3, ttl_seconds: int = 86400) -> tuple[dict, bool]:
    cache.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(json.dumps({"url":url,"params":params}, sort_keys=True).encode()).hexdigest()
    path = cache / f"{key}.json"
    if path.is_file() and time.time()-path.stat().st_mtime <= ttl_seconds:
        return json.loads(path.read_text(encoding="utf-8")), True
    error = None
    for attempt in range(retries):
        try:
            response = session.get(url, params=params, timeout=45)
            response.raise_for_status()
            data = response.json()
            path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            time.sleep(0.15)
            return data, False
        except (requests.RequestException, ValueError) as exc:
            error = exc
            if attempt + 1 < retries:
                time.sleep(2 ** attempt)
    raise RuntimeError(f"GBIF request failed for {url}: {error}")


def _cell_index(lat: float, lon: float, uncertainty_m: float, lats, lons, row0: str) -> int | None:
    """Return a cell only if a conservative uncertainty rectangle fits inside it."""
    def edges(v):
        mid = [(v[i]+v[i+1])/2 for i in range(len(v)-1)]
        return [v[0] - (mid[0]-v[0]), *mid, v[-1] + (v[-1]-mid[-1])]
    lats, lons = list(map(float, lats)), list(map(float, lons))
    le, oe = edges(lats), edges(lons)
    # official_grid exports GFS north-first and WRF south-first
    lat_order = list(range(len(lats)))
    if row0 == "north":
        lat_order.reverse()
    dlat = uncertainty_m / 110_574.0
    dlon = uncertainty_m / max(1.0, 111_320.0 * math.cos(math.radians(lat)))
    candidates=[]
    for row, original in enumerate(lat_order):
        ys=sorted((le[original],le[original+1]))
        for col, x in enumerate(lons):
            xs=sorted((oe[col],oe[col+1]))
            if xs[0] <= lon <= xs[1] and ys[0] <= lat <= ys[1]:
                if lon-dlon >= xs[0] and lon+dlon <= xs[1] and lat-dlat >= ys[0] and lat+dlat <= ys[1]:
                    candidates.append(row*len(lons)+col)
    return candidates[0] if len(candidates)==1 else None


def update_occurrences(static_path, output_dir, cache_dir, session=None, page_size=300, cache_ttl_seconds=86400) -> dict:
    import numpy as np
    from andesguardian.geography.official_grid import load_static

    arrays=load_static(static_path)
    gfs_lats, gfs_lons = arrays["gfs_lats"], arrays["gfs_lons"]
    wrf_lats, wrf_lons = arrays["wrf_lats"], arrays["wrf_lons"]
    def bounds(lat, lon):
        def edges(x):
            mid=(x[:-1]+x[1:])/2
            return np.r_[x[0]-(mid[0]-x[0]),mid,x[-1]+(x[-1]-mid[-1])]
        a,b=edges(lat),edges(lon)
        return min(b),min(a),max(b),max(a)
    west,south,east,north=bounds(wrf_lats,wrf_lons)
    geometry=f"POLYGON(({west} {south},{east} {south},{east} {north},{west} {north},{west} {south}))"
    cache=Path(cache_dir); session=session or requests
    raw_counts={}; retained=[]; rejected={}; taxon_match_failures={}; cache_hits=0; taxon_info={}
    for species in SPECIES:
        taxon,hit=_get_json(f"{API}/species/match",{"name":species["name"],"strict":"true","verbose":"true"},cache,session,ttl_seconds=cache_ttl_seconds); cache_hits+=int(hit)
        if taxon.get("rank")!="SPECIES" or taxon.get("status")!="ACCEPTED" or taxon.get("canonicalName")!=species["name"]:
            taxon_match_failures[species["id"]]={"reason":"Taxon match not accepted/exact","match":taxon.get("scientificName")}; continue
        key=taxon["usageKey"]; taxon_info[species["id"]]={"taxonKey":key,"scientificName":taxon.get("scientificName"),"family":taxon.get("family"),"rank":taxon.get("rank"),"taxonomicStatus":taxon.get("status")}
        params={"taxonKey":key,"geometry":geometry,"occurrenceStatus":"PRESENT","hasCoordinate":"true","limit":0}
        count,hit=_get_json(f"{API}/occurrence/search",params,cache,session,ttl_seconds=cache_ttl_seconds); cache_hits+=int(hit); expected=count.get("count",0); raw_counts[species["id"]]=expected
        rows=[]
        for offset in range(0,expected,page_size):
            query={**params,"limit":page_size,"offset":offset}
            page,hit=_get_json(f"{API}/occurrence/search",query,cache,session,ttl_seconds=cache_ttl_seconds); cache_hits+=int(hit); rows.extend(page.get("results",[]))
            if page.get("endOfRecords"): break
        if len(rows) != expected:
            raise RuntimeError(f"GBIF returned {len(rows)} of {expected} records for {species['name']}; refusing an incomplete export")
        for rec in rows:
            why=None
            if rec.get("acceptedTaxonKey") not in (None,key): why="taxon-mismatch"
            elif rec.get("occurrenceStatus") not in ("PRESENT","DETECTED"): why="not-present"
            elif rec.get("license") not in LICENSES: why="license-not-approved"
            elif rec.get("establishmentMeans") in ("CULTIVATED","CAPTIVE","INTRODUCED"): why="non-wild-establishment"
            elif rec.get("geodeticDatum") not in (None,"WGS84","EPSG:4326"): why="unsupported-datum"
            elif not rec.get("eventDate"): why="missing-event-date"
            elif rec.get("decimalLatitude") is None or rec.get("decimalLongitude") is None: why="missing-coordinates"
            elif not (south <= rec["decimalLatitude"] <= north and west <= rec["decimalLongitude"] <= east): why="outside-domain"
            elif rec.get("coordinateUncertaintyInMeters") is None or rec["coordinateUncertaintyInMeters"] < 0: why="unknown-coordinate-uncertainty"
            if why:
                rejected[why]=rejected.get(why,0)+1; continue
            lat,lon=float(rec["decimalLatitude"]),float(rec["decimalLongitude"]); uncertainty=float(rec["coordinateUncertaintyInMeters"])
            gfs=_cell_index(lat,lon,uncertainty,gfs_lats,gfs_lons,"north")
            wrf=_cell_index(lat,lon,uncertainty,wrf_lats,wrf_lons,"south")
            retained.append({"recordId":str(rec["key"]),"speciesId":species["id"],"scientificName":species["name"],"eventDate":rec["eventDate"],"coordinateUncertaintyMeters":uncertainty,"datasetKey":rec.get("datasetKey"),"license":rec["license"],"basisOfRecord":rec.get("basisOfRecord"),"geographyIssues":rec.get("issues",[]),"gfsCellIndex":gfs,"wrfCellIndex":wrf,"publicCoordinates":False})
    # Only records with a conservative cell association are exported at all.
    # A GBIF occurrence key can resolve to a more precise source position, so
    # retaining keys for non-assignable/threatened records would weaken privacy.
    dedup={r["recordId"]:r for r in retained}; duplicate_count=len(retained)-len(dedup); retained=list(dedup.values())
    if duplicate_count: rejected["duplicate-source-id"]=duplicate_count
    eligible_counts={}
    for record in retained:
        eligible_counts[record["speciesId"]]=eligible_counts.get(record["speciesId"],0)+1
    assignable=[record for record in retained if record["gfsCellIndex"] is not None or record["wrfCellIndex"] is not None]
    out=Path(output_dir); out.mkdir(parents=True,exist_ok=True)
    product={"metadata":{"schemaVersion":"1","dataset":"GBIF occurrence search API","source":f"{API}/occurrence/search","queryGeometry":geometry,"domain":"official WRF cell-edge bounds from static.npz","acquiredAt":datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00","Z"),"pageSize":page_size,"taxa":taxon_info,"taxonMatchFailures":taxon_match_failures,"rawCounts":raw_counts,"eligibleRecordsBySpecies":eligible_counts,"retainedRecords":len(assignable),"eligibleButNotCellAssignable":len(retained)-len(assignable),"rejectedCounts":rejected,"cacheHits":cache_hits,"coordinatesWithheld":True,"recordIdentifiersWithheldWhenNoUniqueCell":True,"licensePolicy":"CC0 and CC-BY only; NC/ND/restricted licenses excluded from public output.","associationRule":"Occurrence circle (coordinateUncertaintyInMeters) must fit wholly within one official rectangular cell; missing/oversized uncertainty is not assigned.","recordsAreAbundance":False,"speciesAbsenceInference":False},"occurrences":assignable}
    destination=out/"occurrences.json"; destination.write_text(json.dumps(product,separators=(",",":"),ensure_ascii=False),encoding="utf-8")
    return product


def export_species_catalog(occurrences_product: dict, output: str | Path) -> dict:
    from collections import Counter
    occurrence_species=Counter(x["speciesId"] for x in occurrences_product["occurrences"])
    national_status={"puya-raimondii":("EN","https://sinia.minam.gob.pe/normas/aprueban-categorizacion-especies-amenazadas-flora-silvestre"),"polylepis-weberbaueri":("VU","https://doi.org/10.3390/f16060957")}
    scope_es={"puya-raimondii":"Global: UICN, evaluación 2009. Perú: DS 043-2006-AG.","polylepis-weberbaueri":"Global: UICN, edición 2024-1. Perú: VU reportado por literatura nacional; marcos separados.","polylepis-sericea":"Global: categoría VU indicada por GBIF/IUCN; fecha y versión del assessment primario no confirmadas.","anairetes-alpinus":"Global: UICN, evaluación del 12-05-2025.","zonotrichia-capensis":"Global: UICN, evaluación del 10-02-2020."}
    species=[]
    for s in SPECIES:
        national=national_status.get(s["id"])
        species.append({"id":s["id"],"commonName":s["commonName"],"scientificName":s["name"],"taxonomicGroup":s["group"],"conservationCategory":s["status"],"conservationSource":s["statusUrl"],"conservationScope":scope_es[s["id"]],"nationalConservationCategory":national[0] if national else None,"nationalConservationSource":national[1] if national else None,"description":s["description"],"documentedDistribution":"Registros GBIF en el dominio WRF; no equivale a distribución total ni presencia actual confirmada.","habitat":s["habitat"],"threats":s["threats"],"fireRelationship":"Sin relación causal ni respuesta específica al fuego validada para esta especie en la bibliografía revisada; el contexto de fuego/Polylepis no demuestra efecto individual.","weatherSensitivity":s["weatherSensitivity"],"references":[{"title":url,"url":url} for url in s["sourceRefs"]],"historicalProfileAvailable":False,"recordCount":occurrence_species.get(s["id"],0)})
    result={"metadata":{"schemaVersion":"1","source":"curated taxonomy/conservation references plus GBIF occurrence records","acquiredAt":occurrences_product["metadata"]["acquiredAt"],"statusCategoriesAreGlobalOrExplicitlyScoped":True},"species":species}
    Path(output).write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    return result


def export_exposure(
    occurrences_product: dict,
    gfs_path: str | Path,
    output_dir: str | Path,
    ai_path: str | Path | None = None,
) -> dict:
    """Join safe occurrence-cell associations to independent GFS/AI forecasts."""
    from collections import defaultdict

    import numpy as np

    from andesguardian.export.weather_json import validate_forecast
    from andesguardian.fire_weather.indicators import derive_fire_weather

    forecasts: dict[str, dict] = {"gfs": json.loads(Path(gfs_path).read_text(encoding="utf-8"))}
    validate_forecast(forecasts["gfs"])
    if forecasts["gfs"]["metadata"]["resolution"] != "gfs":
        raise ValueError("GFS exposure input must have the official 17×13 resolution")
    if ai_path is not None and Path(ai_path).is_file():
        ai = json.loads(Path(ai_path).read_text(encoding="utf-8"))
        validate_forecast(ai)
        if ai["metadata"]["resolution"] != "ai":
            raise ValueError("AI exposure input must preserve the official 70×35 WRF resolution")
        if ai["metadata"].get("sourceForecastId") != forecasts["gfs"]["metadata"]["forecastId"]:
            raise ValueError("AI exposure forecast is not derived from the current GFS dataset")
        forecasts["ai"] = ai

    gfs_id = forecasts["gfs"]["metadata"]["forecastId"]
    live_manifest_path = Path(output_dir).parent / "manifest.json"
    live_manifest = json.loads(live_manifest_path.read_text(encoding="utf-8")) if live_manifest_path.is_file() else None
    if live_manifest is not None and live_manifest.get("datasetId") != gfs_id:
        raise ValueError("Biodiversity exposure forecast ID does not match the live GFS manifest")
    if live_manifest is not None and "ai" in forecasts:
        expected_ai = live_manifest.get("ai", {}).get("forecastId")
        if expected_ai != forecasts["ai"]["metadata"]["forecastId"]:
            raise ValueError("AI exposure forecast ID does not match the live manifest")

    sectors = []
    metrics = ("vpdKpa", "fmi", "sharplesF", "windSpeedMs")
    for resolution, forecast in forecasts.items():
        derived = derive_fire_weather(forecast)
        index_key = "gfsCellIndex" if resolution == "gfs" else "wrfCellIndex"
        grouped: dict[tuple[str, int], list[dict]] = defaultdict(list)
        cell_count = len(forecast["grid"]["cells"])
        for record in occurrences_product["occurrences"]:
            index = record.get(index_key)
            if index is None:
                continue
            if not isinstance(index, int) or not 0 <= index < cell_count:
                raise ValueError(f"Occurrence has invalid {resolution.upper()} cell index")
            grouped[(record["speciesId"], index)].append(record)

        for (species_id, cell_index), records in grouped.items():
            cell_series = [frame[cell_index] for frame in derived["values"]]
            item = {
                "speciesId": species_id,
                "cellIndex": cell_index,
                "cellId": forecast["grid"]["cells"][cell_index]["id"],
                "forecastId": forecast["metadata"]["forecastId"],
                "sourceGfsForecastId": gfs_id,
                "resolution": resolution,
                "nominalResolutionKm": 27 if resolution == "gfs" else 3,
                "recordCount": len(records),
                "recordIds": [record["recordId"] for record in records],
                "period": {"from": forecast["metadata"]["validTimes"][0], "to": forecast["metadata"]["validTimes"][-1]},
                "hoursAvailable": len(cell_series),
                "coordinateUncertaintyMaximumMeters": max(record["coordinateUncertaintyMeters"] for record in records),
                "thresholdExceedanceHours": None,
                "thresholdsConfigured": False,
            }
            for metric in metrics:
                values = np.array([np.nan if cell[metric] is None else cell[metric] for cell in cell_series], dtype=float)
                valid = np.flatnonzero(np.isfinite(values))
                prefix = {"vpdKpa": "VpdKpa", "fmi": "Fmi", "sharplesF": "SharplesF", "windSpeedMs": "WindSpeedMs"}[metric]
                if len(valid):
                    index = int(valid[np.argmax(values[valid])])
                    item[f"max{prefix}"] = float(values[index])
                    item[f"max{prefix}At"] = forecast["metadata"]["validTimes"][index]
                else:
                    item[f"max{prefix}"] = None
                    item[f"max{prefix}At"] = None
            item["meanVpdKpa"] = float(np.nanmean([cell["vpdKpa"] for cell in cell_series])) if any(cell["vpdKpa"] is not None for cell in cell_series) else None
            item["meanSharplesF"] = float(np.nanmean([cell["sharplesF"] for cell in cell_series])) if any(cell["sharplesF"] is not None for cell in cell_series) else None
            sectors.append(item)

    sectors.sort(key=lambda item: (item["resolution"], item["maxSharplesF"] is None, -(item["maxSharplesF"] or 0), -(item["maxVpdKpa"] or 0)))
    source_forecasts = {"gfs": gfs_id, "ai": forecasts["ai"]["metadata"]["forecastId"] if "ai" in forecasts else None}
    available_resolutions = list(forecasts)
    product = {
        "metadata": {
            "schemaVersion": "1",
            "status": "available" if sectors else "unavailable",
            "reason": None if sectors else "No occurrence uncertainty area fits wholly inside an official cell at the available resolution(s).",
            "forecastId": gfs_id,
            "sourceForecastIds": source_forecasts,
            "availableResolutions": available_resolutions,
            "sourceOccurrenceDataset": "GBIF occurrence API",
            "sourceAcquiredAt": occurrences_product["metadata"]["acquiredAt"],
            "methodologyVersion": "fire-weather-v1",
            "computedAt": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
            "prioritization": "experimental meteorological surveillance exposure; continuous F/VPD ordering; not an official alert",
            "biologicalImpactProbability": None,
            "ai": {"status": "available" if "ai" in forecasts else "unavailable", "forecastId": source_forecasts["ai"], "reason": None if "ai" in forecasts else "No validated AI checkpoint/adapter is configured."},
            "thresholdsConfigured": False,
        },
        "sectors": sectors,
    }
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "exposure.json").write_text(json.dumps(product, ensure_ascii=False, indent=2), encoding="utf-8")
    export_species_catalog(occurrences_product, out / "species.json")
    (out / "occurrences.json").write_text(json.dumps(occurrences_product, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    files = {name: hashlib.sha256((out / name).read_bytes()).hexdigest() for name in ("species.json", "occurrences.json", "exposure.json")}
    gfs_records = [record for record in occurrences_product["occurrences"] if record.get("gfsCellIndex") is not None]
    wrf_records = [record for record in occurrences_product["occurrences"] if record.get("wrfCellIndex") is not None]
    manifest = {
        "schemaVersion": "1", "dataset": "GBIF occurrence API", "source": f"{API}/occurrence/search",
        "taxonomicSource": "GBIF Species Match API; conservation statuses separately sourced in curated species catalog",
        "acquiredAt": occurrences_product["metadata"]["acquiredAt"], "sourceForecastIds": source_forecasts,
        "indicatorSet": "fire-weather-v1", "recordsRetrieved": sum(occurrences_product["metadata"]["rawCounts"].values()),
        "recordsRetained": len(occurrences_product["occurrences"]), "recordsCellAssociated": len(occurrences_product["occurrences"]),
        "eligibleRecordsNotCellAssignable": occurrences_product["metadata"].get("eligibleButNotCellAssignable", 0),
        "recordsRejected": sum(value for value in occurrences_product["metadata"]["rejectedCounts"].values() if isinstance(value, int)),
        "recordsAssociatedByResolution": {
            "gfs": {"forecastId": gfs_id, "records": len(gfs_records), "uniqueCells": len({record["gfsCellIndex"] for record in gfs_records})},
            "ai": {"forecastId": source_forecasts["ai"], "records": len(wrf_records), "uniqueCells": len({record["wrfCellIndex"] for record in wrf_records}), "available": "ai" in forecasts},
        },
        "rejectedCounts": occurrences_product["metadata"]["rejectedCounts"],
        "taxonMatchFailures": occurrences_product["metadata"].get("taxonMatchFailures", {}),
        "sourcePages": {"gbifOccurrence": "https://techdocs.gbif.org/en/openapi/v1/occurrence", "gbifUse": "https://techdocs.gbif.org/en/data-use/"},
        "files": files,
    }
    manifest["recordAccountingMatches"] = manifest["recordsRetrieved"] == (
        manifest["recordsRetained"] + manifest["eligibleRecordsNotCellAssignable"] + manifest["recordsRejected"]
    )
    if not manifest["recordAccountingMatches"]:
        raise ValueError("GBIF record accounting is inconsistent; refusing to publish an incomplete product")
    (out / "biodiversity-manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    if live_manifest is not None:
        live_manifest.setdefault("files", {}).update({f"biodiversity/{name}": digest for name, digest in files.items()})
        live_manifest["availability"]["biodiversityExposure"] = {
            "status": product["metadata"]["status"], "reason": product["metadata"]["reason"],
            "forecastId": gfs_id, "sourceForecastIds": source_forecasts,
            "recordsRetrieved": manifest["recordsRetrieved"], "recordsRetained": manifest["recordsRetained"],
            "cellAssociatedRecords": manifest["recordsCellAssociated"], "speciesCatalog": len(SPECIES),
        }
        temp = live_manifest_path.with_suffix(".json.tmp")
        temp.write_text(json.dumps(live_manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        temp.replace(live_manifest_path)
    return {"manifest": manifest, "exposure": product}
