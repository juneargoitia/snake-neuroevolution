# Neuro-Snake: Optimización de Redes Neuronales mediante Algoritmos Genéticos

Optimización y heurística · Grado en Ciencia e Ingeniería de Datos · ULPGC · 2026-2027

**Sara Dévora Ortega y June Argoitia Aguirrezabalaga**

---

## Descripción del Proyecto

En lugar de utilizar algoritmos de aprendizaje supervisado o descenso por gradiente, este sistema modela cada individuo de una población como una **Red Neuronal Feedforward** cuyos pesos y sesgos forman su cromosoma (ADN). A lo largo de sucesivas generaciones, los agentes interactúan con el entorno y evolucionan mediante selección elitista, cruce uniforme y mutación gaussiana.

### Características principales
* **Entorno interactivo en Pygame:** Tablero de $20 \times 20$ celdas con panel lateral de telemetría en tiempo real (generación, récord histórico, fitness, barra de energía y visualización activa de sensores).
* **Modo doble de ejecución:** Entrenamiento acelerado sin renderizado gráfico (`render=False`) y modo de exhibición en vivo (`watch`) con control dinámico de FPS y pausa.
* **Red Neuronal desde cero en NumPy:** Implementación pura sin *frameworks* externos de Deep Learning para transparentar el proceso matemático de propagación y optimización.

---

## Arquitectura Técnica

### 1. Entorno y Sensores (`src/game.py`)
En cada fotograma, el agente percibe el entorno mediante un vector de **8 variables de entrada**, todas relativas a la orientación actual de la cabeza:
- **3 sensores de distancia a obstáculos mediante rayos (`_ray`):** Calculan $1 / d$ (donde $d$ es el número de celdas hasta la pared o el propio cuerpo) en las direcciones recto, derecha e izquierda ($1.0$ si el obstáculo está pegado a la cabeza).
- **2 distancias normalizadas a la comida:** Proyección frontal (`ahead / GRID_WIDTH`) y lateral (`side / GRID_WIDTH`) de la manzana respecto al eje de avance de la serpiente.
- **3 indicadores de posición relativa de la comida:** Señales binarias (`0.0` / `1.0`) que indican si la manzana está delante (`ahead > 0`), a la derecha (`side > 0`) o a la izquierda (`side < 0`).

La red devuelve 3 posibles acciones: `0` (seguir recto), `1` (girar 90° a la derecha) o `2` (girar 90° a la izquierda).

### 2. Red Neuronal (`src/neural_network.py`)
* **Topología:** `8 -> 16 -> 3` (**195 parámetros** entrenables entre pesos y sesgos).
* **Activación:** Función `ReLU` en la capa oculta y selección mediante `argmax` en la capa de salida.

### 3. Algoritmo Genético y Función Objetivo (`src/genetic_algorithm.py`)
* **Población y Evolución:** 150 individuos por generación durante 100 generaciones, con selección elitista del 15%, cruce uniforme (50% de genes de cada progenitor) y mutación gaussiana ($p = 0.08$, $\sigma = 0.3$).
* **Función de Fitness:** Combina una recompensa cuadrática por manzanas recolectadas (`SCORE_W = 1000`) con *distance shaping* (`SHAPING_W = 20`, sumando $+1.0$ al acercarse a la manzana y $-1.5$ en caso contrario):

$$\text{Fitness} = (\text{manzanas}^2 \times 1000) + (\text{manzanas} \times 500) + (20 \times \text{shaping})$$

* **Control anti-bucles:** Límite dinámico de pasos sin comer ($100 \times \text{longitud}$).

---

## Resultados Obtenidos

Tras entrenar durante 100 generaciones con una población de 150 individuos, el algoritmo muestra una clara convergencia ascendente tanto en el fitness máximo como en la media poblacional, alcanzando su pico máximo en la Generación 68 con un récord superior a las 120 manzanas en una sola partida:

![Evolución del Fitness](results/fitness_evolution.png)

---

## Estructura del Repositorio

```text
snake-neuroevolution/
├── src/
│   ├── game.py               
│   ├── neural_network.py     
│   ├── genetic_algorithm.py  
│   ├── plotter.py            
│   └── main.py               
├── models/
│   └── best_brain.npy        
├── results/
│   └── fitness_evolution.png 
├── requirements.txt          
└── README.md                 
```

---

## Ejecución

```bash
# Instalar dependencias
pip install -r requirements.txt

# Entrenar el modelo (genera models/best_brain.npy y results/fitness_evolution.png)
python -m src.main train

# Ver partidas en directo con el modelo entrenado
python -m src.main watch
```
