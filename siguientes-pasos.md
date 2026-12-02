# CO-BUILD: qué cambiar en el repo para respaldar la narrativa

30 nov 2026. Revisado `iaac-maai/research_studio_team_4`: `main` (con los PR #8 a #15 ya fusionados) y la rama `chore/cleanup-after-merge` (974a656). Comparado con `narrativa.md`, `que-hacemos-diferente.md` y las 7 preguntas de "profesor duro".

## Lo bueno primero

El equipo avanzó mucho hoy. Ya están en `main` la persona, las tres reacciones, el margen según velocidad y el direccional. RESEARCH_CONTEXT ya incluye la persona en el alcance, con el acuerdo del equipo. El README es honesto: separa el contacto con el brazo parado y en movimiento, avisa de que el tiempo de cálculo no se cuenta y dice "10 runs, una indicación, no una conclusión". Eso ya responde a medias a las preguntas 2 y 3.

## El problema más serio que veo ahora

**Los datos todavía no apoyan la frase central "replanificar evita quedarse parado".** En el propio README:
- La replanificación encuentra un camino en **24 de 468 intentos**; con margen según velocidad, en **28 de 928**. Casi siempre **espera**, igual que "parar". Replanificar gana porque **comprueba si el camino que le queda choca**, no la distancia en todas direcciones, y no porque esquive.
- "Parar se atasca" depende en buena parte de que la persona simulada **se mete dentro del brazo parado y se queda ahí** (14 a 19 s de contacto con el brazo parado de media). Una persona real no hace eso. Si un profesor lo ve, la conclusión principal cae.

Los dos primeros puntos de la lista atacan esto.

## Lista priorizada

| # | Qué hacer | Por qué (qué pregunta responde) | Esfuerzo | Quién |
|---|---|---|---|---|
| 1 | **Persona "educada":** que se pare a ~0,3 m del brazo en vez de atravesarlo (opción `--person yields`). Repetir el benchmark con las dos personas. | Sin esto, "parar se atasca" se puede atribuir a un fallo de la simulación (preg. 2). Es la base de toda la narrativa. | Bajo-medio (½ día) | Emma |
| 2 | **Escenario de pladur:** la persona tiene un punto de trabajo en B (atornilla, ~10-20 s quieta) y va y viene a un acopio, en vez de caminar al azar. El robot lleva la "placa" de A (acopio) a B (pared). | Responde a la preg. 7 ("¿para qué planificar si solo sujeta?") y a la 1 (lo nuevo es el caso del pladur). Hoy el escenario no es pladur, es un pasillo. | Medio (1 día) | Emma |
| 3 | **Corregir las métricas:** (a) sumar el tiempo de cálculo al tiempo de tarea o publicar las dos columnas; (b) comparar tiempos solo sobre las semillas en que **todos** terminan; (c) mostrar siempre éxito + tiempo + contacto en movimiento juntos. | Preg. 3. Hoy el "49 s" de parar sale de sus 4 casos fáciles. | Bajo (2-3 h) | Emma |
| 4 | **Más semillas y una escena más:** 50-100 semillas (el benchmark dura minutos en el MacBook) y 2-3 escenas (los layouts CSV de `roboarm_mujoco/environments`). Dar intervalos de confianza (bootstrap) y test emparejado. | Preg. 3 ("10 casos no es significativo"). | Bajo de código, horas de cálculo | Emma + Amelia (escenas) |
| 5 | **Umbrales iguales para parar y replanificar:** hoy parar reanuda a 0,4 m y replanificar a 0,2 m. Probar parar con 0,25 m. | Que no digan que el baseline está en desventaja (preg. 1 y 3). | Muy bajo | Emma |
| 6 | **Decidir el papel de RL esta semana.** Hoy solo hay protocolo (`roboarm_mujoco/rl/PROTOCOL.md`, tarea T1 "alcanzar", sin persona) y ningún entorno Gymnasium. Propuesta: T1 con la persona (`human.py` ya es determinista por semilla) y comparar RL vs RRT con las mismas métricas. Si no da tiempo, decirlo como trabajo futuro y **no** prometerlo. | Preg. 5. El riesgo es que cada miembro cuente una historia distinta. | Alto (entorno + entrenamiento: 1-2 semanas) | Karthik (+ Emma para la persona) |
| 7 | **Actualizar RESEARCH_CONTEXT y README raíz:** quitar "In review" (#10 y #11 ya están fusionados), cambiar el título ("Learning Efficient Robot Motion Under Constraints" no menciona a la persona) y añadir una sección corta de **evolución** (asistente con perfiles → movimiento con restricciones → persona que se mueve, cada paso por un feedback concreto). Las ramas de archivo que nombra (`archive/cobuild-original`, `archive/cobuild-integrated-app`) no existen en el remoto. | Preg. "cambiáis de tema cada semana". | Bajo (1 h) | Emma |
| 8 | **Margen según ISO de verdad:** añadir la distancia de frenado del robot (velocidad del brazo × tiempo de parada) a la fórmula. Hoy solo cuenta la velocidad de la persona, y el README lo reconoce. | Credibilidad cuando se cite la norma ISO/TS 15066. | Bajo | Emma |
| 9 | **Bug pendiente:** `replan_move` sigue fijando `margin=cfg.HUMAN_MARGIN` al importar (`human_aware.py:136`) y la llamada de la línea 238 no le pasa el margen. Hoy funciona por el orden de los imports. Pasar el margen explícitamente. | Robustez; evita resultados mal medidos sin aviso. | Muy bajo | Emma |
| 10 | **Correr una vez con OMPL** (`backend` ya existe) y anotar el tiempo de replanificación. | Preg. 6 ("¿por qué no MoveIt?"): OMPL es lo que MoveIt usa por dentro. | Bajo | Quien tenga OMPL instalado |
| 11 | **Hablar con 1-2 montadores o con una startup de robótica de obra.** | Preg. 4 ("¿quién paga?"). Ningún código responde a esto. | 1-2 llamadas | Todo el equipo |

**Si solo hay tiempo para tres:** 1, 2 y 3. Sin ellos, la frase central no se sostiene. Con ellos, el resto es mejorar algo que ya funciona.

## Qué enseñar en la presentación

1. **Evolución en una diapositiva:** qué dijeron en la entrega intermedia → qué cambiamos y por qué.
2. **GIF a tres columnas** (ignorar / parar / replanificar) en el escenario de pladur, con la misma semilla.
3. **Un gráfico de compromiso:** eje X tareas terminadas, eje Y contacto con el brazo en movimiento, un punto por estrategia y margen (fijo, velocidad, direccional). Es la imagen de "cuánto cuesta la seguridad".
4. **Honestidad explícita:** "el algoritmo no es nuevo (MARSHA, STAP); lo nuestro es el caso del pladur y la medida". Lo mejor es decirlo antes de que lo pregunten.
5. **Límites:** 2D, persona simulada, sin validación real.

## Una pregunta para ti

¿Cuándo es la entrega final? Si queda menos de 2 semanas, recomiendo dejar RL como trabajo futuro y concentrarse en 1-5.
