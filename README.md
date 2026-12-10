# socialtam

Repositorio para el proyecto socialtam. 

- 00_docs/ contiene las instrucciones
- 10_data/ contiene las carpetas de datos (gitignored)
- 20_code/ contiene el código 
- 30_out/ contiene las imágenes, tablas, etc. con resultados

Para replicar 
1. Clonar el repositorio 
2. Inicializar un entorno virtual e instalar las librerías 
```
python -m venv .venv

.venv\Scripts\python -m pip install -r requirements.txt
```

3. Ejecutar main para mostrar los resultados del código y benchmark.py para evaluar su desempeño 
```
.venv\Scripts\python 20_code/main.py --data_path=".../grande"
.venv\Scripts\python 20_code/benchmark.py --data_path=".../grande"
```