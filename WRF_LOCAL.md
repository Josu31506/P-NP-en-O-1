# Configuración local de WRF 4.5 en WSL

Este documento registra el procedimiento que permitió compilar WRF 4.5 en Ubuntu bajo WSL. El código fuente y los artefactos viven fuera de este repositorio, en `~/wrf-local/WRFV4.5`; no es necesario clonar otro repositorio Git. La receta corresponde al entorno usado el 1 de diciembre de 2026: Ubuntu Resolute, GCC/GFortran 15.2.0 y netCDF 4.9.3 / netCDF-Fortran 4.6.2.

## Qué quedó compilado

- `main/real.exe` y `main/wrf.exe`, con enlaces simbólicos en `run/`.
- Compilación **serial** (`STUBMPI`); no es una compilación paralela MPI.
- Soporte netCDF enlazado desde `/usr/lib/x86_64-linux-gnu`.
- WRF se configuró sin Jasper, por lo que la configuración indicó que se construiría sin entrada GRIB2.
- `diffwrf`, una utilidad auxiliar, no enlazó por referencias `nf_*` no resueltas. Esto no impidió generar los ejecutables `real.exe` y `wrf.exe`.

La reconstrucción limpia tardó aproximadamente 15 minutos en esa computadora. El tiempo depende del hardware. Compilar los ejecutables no prepara datos meteorológicos ni ejecuta una simulación.

## 1. Dependencias del sistema

En WSL/Ubuntu:

```bash
sudo apt update
sudo apt install -y build-essential gfortran cpp m4 csh tcsh perl wget tar \
  libnetcdf-dev libnetcdff-dev netcdf-bin zlib1g-dev libpng-dev
```

En esta versión de Ubuntu, `libjasper-dev` no estaba disponible en los repositorios (`Unable to locate package`). Se continuó sin Jasper; por eso WRF se configuró sin GRIB2 I/O. Si se necesita leer GRIB2 directamente en otra máquina, hay que resolver Jasper/JasPer y volver a ejecutar `./configure` allí.

Verificar las herramientas y las rutas de netCDF:

```bash
gcc --version | head -n 1
gfortran --version | head -n 1
nc-config --version
nf-config --version
nf-config --prefix
nf-config --flibs
```

En el entorno probado, `nf-config --prefix` devolvió `/usr` y `nf-config --flibs` señaló las bibliotecas `-lnetcdff -lnetcdf` bajo `/usr/lib/x86_64-linux-gnu`.

## 2. Descargar y extraer la versión

Se usó el tarball oficial de la versión 4.5, sin clonar un repositorio:

```bash
mkdir -p ~/wrf-local
cd ~/wrf-local
wget -O WRF-v4.5.tar.gz \
  https://github.com/wrf-model/WRF/releases/download/v4.5/v4.5.tar.gz
tar -xzf WRF-v4.5.tar.gz
cd ~/wrf-local/WRFV4.5
```

Conservar el tarball junto al árbol extraído permite reconstruir la instalación desde la misma fuente. Los parches descritos abajo se aplican al árbol extraído.

## 3. Ajustes necesarios para GCC 15 y las herramientas Registry

### Prototipo de `grib_local_ibm`

GCC 15 rechazó el prototipo antiguo en `external/io_grib1/MEL_grib1/pack_spatial.c`. Se especificó el argumento `double`:

```bash
file=external/io_grib1/MEL_grib1/pack_spatial.c
sed -i 's/unsigned long grib_local_ibm();/unsigned long grib_local_ibm(double);/' "$file"
grep -n 'grib_local_ibm' "$file"
```

La declaración y la definición deben concordar. Si el `sed` no encuentra el prototipo antiguo, inspeccionar el archivo antes de editar para evitar duplicar cambios.

### Conservar flags de compatibilidad en `tools/Makefile`

El `Makefile` de `tools` asignaba `CFLAGS = $(CC_TOOLS_CFLAGS)`, y al invocar `make` con `CC_TOOLS_CFLAGS` explícito desaparecían las opciones necesarias para que GCC 15 compilara código C antiguo. En `tools/Makefile`, la asignación usada fue:

```make
CFLAGS = $(CC_TOOLS_CFLAGS) -std=gnu17 -Wno-error=implicit-function-declaration -Wno-error=implicit-int -Wno-error=incompatible-pointer-types #-ansi
```

Esto permite compilar los generadores antiguos que emiten declaraciones implícitas sin tratarlas como errores fatales. La corrección debe mantenerse en una reinstalación nueva de WRF 4.5.

### Generar Registry con `MAX_HISTORY=25`

Es importante que `tools/gen_streams` se compile con `-DMAX_HISTORY=25`. Si se omite, Registry genera el boilerplate solo hasta `auxhist11`, mientras que el código/configuración requiere streams hasta `auxhist23`; después aparecen includes y referencias ausentes. Para reconstruir las herramientas:

```bash
make -C tools CC_TOOLS='gcc -DIWORDSIZE=4 -DMAX_HISTORY=25' \
  CC_TOOLS_CFLAGS='-DNMM_CORE=0'
```

Después de generar Registry, se comprobó que `Registry/io_boilerplate_temporary.inc` contiene `auxhist23_interval_y`, y que se crean includes `REGISTRY_COMM*` dentro de `inc/`. Si se ejecuta `./clean` o se limpia `tools`, volver a construir Registry con esa definición antes de compilar WRF.

## 4. Configurar WRF y netCDF

```bash
cd ~/wrf-local/WRFV4.5
export NETCDF="$(nf-config --prefix)"
export WRFIO_NCD_LARGE_FILE_SUPPORT=1
./configure
```

En el menú se seleccionó **GNU serial** (opción 34 en el menú observado). Esta opción generó `STUBMPI`; no habilita ejecución MPI. La selección exacta puede variar con la versión o el menú de configuración.

Como Jasper no estaba instalado, el configurador mostró que compilaría sin GRIB2 I/O. Al final, verificar `configure.wrf` y corregir `LIB_EXTERNAL` para que apunte a las bibliotecas Fortran instaladas. La línea efectiva utilizada fue:

```make
LIB_EXTERNAL = -L$(WRF_SRC_ROOT_DIR)/external/io_netcdf -lwrfio_nf -L/usr/lib/x86_64-linux-gnu -lnetcdff -lnetcdf
```

Si netCDF está instalado en otra ruta, obtenerla de `nf-config --prefix` y `nf-config --flibs`, y adaptar `LIB_EXTERNAL`; no copiar `/usr/lib/x86_64-linux-gnu` a ciegas. La falta de `-lnetcdff -lnetcdf` en la ruta correcta causó fallos de enlace con símbolos `nf_*`.

## 5. Limpieza y compilación

Tras ajustar `tools/Makefile`, configurar WRF y generar Registry, hacer una limpieza de compilación y volver a compilar. En esta instalación se usó `./clean` (sin `-a`) para quitar objetos y módulos inconsistentes, conservando la configuración y la fuente de Registry:

```bash
cd ~/wrf-local/WRFV4.5
./clean
```

Si la limpieza elimina archivos generados de Registry o las herramientas, repetir el paso de reconstrucción de Registry con `MAX_HISTORY=25` antes de la compilación. No usar `./clean -a` sin revisar primero qué configuración se borrará.

La compilación que terminó correctamente fue:

```bash
./compile em_real -j 4 > compile.log 2>&1
```

`./compile` puede devolver un estado engañoso porque algunos subobjetivos auxiliares ignoran errores. Revisar tanto el resumen del log como los ejecutables:

```bash
tail -n 30 compile.log
ls -lh main/real.exe main/wrf.exe
file main/real.exe main/wrf.exe
ldd main/real.exe | grep -E 'netcdf|not found'
ls -l run/real.exe run/wrf.exe
```

La verificación exitosa mostró el mensaje `Executables successfully built`, ambos binarios ELF, las bibliotecas `libnetcdff.so.7` y `libnetcdf.so.22` resueltas, y enlaces `run/real.exe` y `run/wrf.exe` a `main/`.

Si no se generan los ejecutables, inspeccionar los primeros errores reales, no solo el final del log:

```bash
grep -n -i -B4 -A8 -E \
  'error:|fatal error:|undefined reference|No such file or directory|No rule to make target|Error [0-9]+' \
  compile.log | head -n 160
```

## 6. Límites de lo probado y siguiente uso

La configuración que quedó en `run/namelist.input` era el caso de prueba de WRF (36 horas, dos dominios, paso principal de 90 s); **no** era todavía un caso que reproduzca el conjunto del hackathon. Tampoco se ejecutaron `real.exe` ni `wrf.exe`. Para una simulación hacen falta los archivos de forzamiento `met_em*` de las fechas y dominios correspondientes, además de configurar `namelist.input` para ese caso. No basta con reducir el dominio a unas pocas celdas: la geometría debe coincidir con los datos de entrada y las condiciones de borde.

## Registro de cambios locales realizados

Los cambios de instalación fueron en `~/wrf-local/WRFV4.5`, fuera de este repositorio del hackathon:

1. Corrección del prototipo en `external/io_grib1/MEL_grib1/pack_spatial.c`.
2. Flags de compatibilidad GCC 15 en `tools/Makefile`.
3. Reconstrucción de herramientas/Registry con `MAX_HISTORY=25` para generar los streams hasta `auxhist23`.
4. Ruta de `netcdff` y `netcdf` en `configure.wrf`.
5. Limpieza y compilación completa de `em_real`; se generaron `real.exe` y `wrf.exe`.

Para repetirlo en otra computadora, registrar también las versiones de Ubuntu, compilador y netCDF, ya que los paquetes disponibles y las rutas de bibliotecas pueden cambiar.
