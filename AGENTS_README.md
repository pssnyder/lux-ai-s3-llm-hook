# Lux-AI S3 LLM Agent Overview

## Agent Zero
- Local Ollama LLM-based integration with dynamic decision-making

## Requirements
- Docker installed and running
- Ollama installed in a Docker container with GPU access
- Ollama container running with the desired model (e.g., `llama3.2:3b`, `qwen2.5-coder:1.5b`, etc.)
- Python 3.10+ environment with the following packages:
  - `numpy`
  - `json`
  - `urllib`
  - `time`
  - `sys`
- `nvtop` or similar GPU monitoring tool (optional but recommended for debugging)
- Lux-AI S3 environment set up for simulation

### Available Agent Zero Models
The following are pre-configured agents that are already set up with defined port numbers and model definitions. You can use these directly or modify them as needed for your own experiments.

| Name | Version | Host | Port | Path |
|---|---|---|---|---|
| llama3b | `llama3.2:3b` | `192.168.50.220` | `:11435` | "agents/agent_zero/agent_llama3b/agent.py" |
| qwencoder | `qwen2.5-coder:1.5b` | `192.168.50.220` | `:11436` | "agents/agent_zero/agent_qwencoder/agent.py" |
| gemma1b | `gemma3:1b` | `192.168.50.220` | `:11437` | "agents/agent_zero/agent_gemma1b/agent.py" |
| deepseekr1 | `deepseek-r1:1.5b` | `192.168.50.220` | `:11438` | "agents/agent_zero/agent_deepseekr1/agent.py" |

### How to start Agent Zero
1. Ensure docker is running with ollama installed.
2. Start a new container with ollama, inserting the name of the model and choose an open port:
   ```bash
   docker run -d --gpus all -v ollama:/root/.ollama -p {OPEN_PORT}:11434 --name {MODEL_NAME} ollama/ollama
   ```
3. Start the model, inserting the container name (model name) and the model version:
    ```bash
    docker exec -it {MODEL_CONTAINER_NAME} ollama run {MODEL_VERSION}
    ```
4. Monitor the logs during simulation to ensure the model is running correctly:
    ```bash
    # Terminal 1
    nvtop

    # Terminal 2
    docker logs -f {MODEL_CONTAINER_NAME}
    ```
5. Run the Lux-AI simulation with the agent, specifying the model main path and output file name:
    ```bash
     luxai-s3 agents/agent_zero/agent_{PLAYER1_AGENT}/main.py agents/agent_zero/agent_{PLAYER2_AGENT}/main.py --output=replay_{YYYYMMDD_HHMM}.html
    ```
    ```bash
    # Tournament Example:
    luxai-s3 agents/agent_zero/agent_{PLAYER1_AGENT}/main.py agents/agent_zero/agent_{PLAYER2_AGENT}/main.py --tournament --tournament-cfg-max-episodes 100 --len 2000 --tournament-cfg-concurrent 4 --tournament-cfg-ranking-system elo
    ```

---

### Agent Zero Deep Dive

#### PILLAR 1: THE STATE EXTRACTOR (THE TRANSLATION LAYER)

- An LLM cannot easily process multi-dimensional float arrays in real-time without
massive mathematical overhead. This class serves as our translation layer.  

- It parses raw numerical board data and converts it into a clean, human-readable,
multiple-choice textual "menu" (e.g., A: Wait, B: Move, C: Sap).  

- This technique (Contextual Cueing) reduces prompt evaluation cost and aligns 
specifically with the model's textual instruction-following strengths.  

```python
class StateExtractor:
    @staticmethod
    def extract_menu(step: int, obs, player_id: str, env_cfg) -> tuple[str, dict]:
        try:
            # See Determine Team Assignments
            # See Extract Match Metrics
            # See Map Dimensions
            # See Parse Relics (Points of Interest)
            # See Parse Enemy Unit Coordinates:
            # See Construct Options Report (LLM System Prompt Message):
            # See Build Options List for Each Living Unit:
            # See Return our Markdown output prompt and the Python-readable lookup dictionary

        except Exception as e:
            # Catch any unexpected errors during state extraction and log them for debugging
            print(f"[StateExtractor Error] {e}", file=sys.stderr)
            raise e
```
**Determine Team Assignments:**  
- Lux S3 uses strings (`player_0` / `player_1`) and corresponding integer index teams (`0` / `1`).
```python
opp_id = "player_1" if player_id == "player_0" else "player_0"
team_id = 0 if player_id == "player_0" else 1
opp_team_id = 1 if team_id == 0 else 0
```

**Extract Match Metrics:**  
- Score and Win counts are vital for high-level tactical adjustments (e.g., playing defensively if winning).
```python
team_points = int(obs["team_points"][team_id])
opp_points = int(obs["team_points"][opp_team_id])
team_wins = int(obs["team_wins"][team_id])
opp_wins = int(obs["team_wins"][opp_team_id])
```

**Map Dimensions:**  
- Default to a standard 24x24 grid. If the observation contains active features, we inspect their shape to dynamically adjust bound checks.
```python
map_h, map_w = 24, 24
if "map_features" in obs:
    for key, val in obs["map_features"].items():
        if hasattr(val, "shape") and len(val.shape) == 2:
            map_h, map_w = val.shape
            break
```

**Parse Relics (Points of Interest):**  
- Relics are the primary scoring nodes in Lux AI S3. We locate active relics using a binary mask array ("relic_nodes_mask") and store their coordinates.
```python
relics = []
if "relic_nodes" in obs:
    r_positions = obs["relic_nodes"]
    r_mask = obs["relic_nodes_mask"]
    for r_idx in range(len(r_mask)):
        if r_mask[r_idx]:  # True if the relic is active and visible
            relics.append({
                "id": f"relic_{r_idx}",
                "x": int(r_positions[r_idx][0]),
                "y": int(r_positions[r_idx][1])
            })
```

**Parse Enemy Unit Coordinates:**  
- We track opponent units to execute offensive/defensive maneuvers (like Sapping).
- We also check the "sensor_mask" to ensure the enemy unit isn't hidden in fog-of-war.
```python
units_mask = obs["units_mask"]
unit_positions = obs["units"]["position"]
unit_energies = obs["units"]["energy"]

enemies = []
for u_idx in range(len(units_mask[opp_team_id])):
    if units_mask[opp_team_id][u_idx]:
        pos = unit_positions[opp_team_id][u_idx]
        is_visible = obs["sensor_mask"][pos[0], pos[1]] if "sensor_mask" in obs else True
        if is_visible:
            enemies.append({
                "id": f"enemy_{u_idx}",
                "x": int(pos[0]),
                "y": int(pos[1]),
                "energy": int(unit_energies[opp_team_id][u_idx])
            })
```

**Construct Options Report (LLM System Prompt Message):**  
- A dense, markdown-formatted match summary that contextually frames the board state.
```python
lines = [
    f"# OPTIONS REPORT - STEP {step}",
    f"Score: US {team_points} (Wins:{team_wins}) | THEM {opp_points} (Wins:{opp_wins})",
    ""
]

# legal_menus maps letter choices back to executable integers: e.g., {"unit_0": {"A": [0,0,0], "B": [1,0,0]}}
legal_menus = {}  
```


**Build Options List for Each Living Unit:**  
```python
for u_idx in range(len(units_mask[team_id])):
    if units_mask[team_id][u_idx]:
        # Extract unit information for each active unit
        unit_id = f"unit_{u_idx}"
        u_x = int(unit_positions[team_id][u_idx][0])
        u_y = int(unit_positions[team_id][u_idx][1])
        u_energy = int(unit_energies[team_id][u_idx])
        
        lines.append(f"## {unit_id.upper()}")
        lines.append(f"Location: [{u_x},{u_y}] | Energy: {u_energy}/400")
        
        # See Computing Manhattan Distances to Relics

        # See Response Options
                
        lines.append("")
        legal_menus[unit_id] = unit_menu

    # Return our Markdown output prompt and the Python-readable lookup dictionary
    return "\n".join(lines), legal_menus
```
**Compute Manhattan Distance to Visible Relics:**  
- Manhattan Distance (|x1 - x2| + |y1 - y2|) is the exact routing math of grid environments.
- This tells the LLM exactly how far away key strategic landmarks are.
```python
relic_info = []
for relic in relics:
    dist = abs(u_x - relic["x"]) + abs(u_y - relic["y"])
    relic_info.append(f"{relic['id']} ({dist} tiles away)")
if relic_info:
    lines.append(f"Status: " + ", ".join(relic_info))
else:
    lines.append("Status: No relics visible nearby")

lines.append("Options:")
unit_menu = {}
option_char_code = ord('A')  # Start our option menu labeling at 'A'
```

**Response Options:**  
*Option A: WAIT (Cost: 0 Energy)*  
- The JAX format action for waiting is `[0, 0, 0]`.
```python
char = chr(option_char_code)
lines.append(f"  - {char}: WAIT (Stay at [{u_x},{u_y}])")
unit_menu[char] = [0, 0, 0]
option_char_code += 1
```

*Options B-E: MOVE Directions (Cost: 20 Energy)*  
- Lux AI S3 movement cost is 20 energy. We only list movement if the unit has the energy.
- Map Codes: 1=UP (`dy=-1`), 2=RIGHT (`dx=1`), 3=DOWN (`dy=1`), 4=LEFT (`dx=-1`).
```python
if u_energy >= 20:
    directions = [
        ("UP", 1, 0, -1),
        ("RIGHT", 2, 1, 0),
        ("DOWN", 3, 0, 1),
        ("LEFT", 4, -1, 0)
    ]
    for label, code, dx, dy in directions:
        nx, ny = u_x + dx, u_y + dy
        # Verify that target coordinates lie within physical map boundaries
        if 0 <= nx < map_w and 0 <= ny < map_h:
            char = chr(option_char_code)
            
            # Strategic Guidance:
            # Pre-calculate whether this movement reduces distance to any active relic.
            # This ensures the LLM doesn't have to perform coordinate arithmetic in its head.
            context_str = ""
            for relic in relics:
                old_dist = abs(u_x - relic["x"]) + abs(u_y - relic["y"])
                new_dist = abs(nx - relic["x"]) + abs(ny - relic["y"])
                if new_dist < old_dist:
                    context_str = f" (closer to {relic['id']})"
                    break
            
            lines.append(f"  - {char}: Move {label} to [{nx},{ny}]{context_str}")
            # Map the character directly to its movement list parameters: [movement_type_code, 0, 0]
            unit_menu[char] = [code, 0, 0]
            option_char_code += 1
```

*Option F+: SAP Actions (Cost: 0 Energy)*  
- Sapping drains 4x the energy of an opposing unit. Range limit: 2 tiles away.
- Action syntax in Lux JAX format: `[0, dx, dy]` where `dx`, `dy` is the relative offset.
```python
for enemy in enemies:
    ex, ey = enemy["x"], enemy["y"]
    dx, dy = ex - u_x, ey - u_y
    # Check Chebyshev/Manhattan distance range boundaries
    if abs(dx) <= 2 and abs(dy) <= 2:
        char = chr(option_char_code)
        lines.append(f"  - {char}: SAP {enemy['id']} at [{ex},{ey}] (reduces enemy energy)")
        unit_menu[char] = [0, dx, dy]
        option_char_code += 1
```

#### PILLAR 2: THE OLLAMA NETWORK CLIENT (THE INFERENCE LAYER)

- Communicates with local container hosts using basic python standard libraries.

>***CRITICAL DESIGN PATTERN:***  
>We use standard library `urllib` instead of third-party libraries (like `requests`).  
>This is because match submission systems and sandboxed tournament runners do not permit custom pip packages. Using urllib makes this code robust and highly portable.  

```python
class OllamaClient:
    # Define your model_name here. (don't update the localhost port, its fixed to 11434 in the Ollama docker container)
    # You'll define a custom container port in the agent class.
    def __init__(self, host: str = "http://localhost:11434", model_name: str = "llama3.2:3b") -> None:
        self.host = host.rstrip('/')
        self.model_name = model_name

    def query_model(self, system_prompt: str, user_prompt: str, response_schema: dict = None) -> dict:
        url = f"{self.host}/api/generate"
        
        # See Build JSON Payload
        
        data_bytes = json.dumps(payload).encode("utf-8")
        retries = 3
        backoff = 1.0
        
        # See Robust Exponential Backoff Retry Loop

        return {}
```

**Build JSON Payload:**
```python
payload = {
    "model": self.model_name,
    "prompt": f"{system_prompt}\n\n### OPTIONS REPORT:\n{user_prompt}",
    "stream": False,
    # We pass a raw JSON Schema directly to Ollama.
    # This locks down the model sampler, forcing it to follow our JSON format.
    "format": response_schema if response_schema else "json",
    "keep_alive": "2h",  # Retain model weights inside GPU VRAM memory space
    "options": {
        "temperature": 0.1,       # Low temperature = highly deterministic decisions
        "num_ctx": 2048,          # Lock context window size to maximize lookup speeds
        "num_predict": 1024       # Safely allocate token limits to accommodate large team boards
    }
}
```

**Robust Exponential Backoff Retry Loop:**  
- If the local Docker host is experiencing high-load thread locks, this loop prevents the entire agent thread from crashing the match.
```python
for attempt in range(retries):
    try:
        req = urllib.request.Request(
            url, 
            data=data_bytes, 
            headers={"Content-Type": "application/json"},
            method="POST"
        )
        with urllib.request.urlopen(req, timeout=30) as response:
            raw_res = response.read().decode("utf-8")
            json_res = json.loads(raw_res)
            response_text = json_res.get("response", "")
            return json.loads(response_text)
            
    except urllib.error.URLError as e:
        if attempt == retries - 1:
            print(f"[Ollama Error] Network query failed: {e}", file=sys.stderr)
            return {}
        time.sleep(backoff)
        backoff *= 2.0
    except json.JSONDecodeError as je:
        print(f"[Ollama Error] JSON decode crash: {je}", file=sys.stderr)
        print(f"[Ollama Error] Raw string that failed to parse: {response_text}", file=sys.stderr)
        return {}
```

#### PILLAR 3: THE GAME COORDINATOR (THE DECISION LAYER)
- Manages the lifecycle of Agent Zero. On initialization, it pre-heats the targeted GPU. At each step, it translates observations, prompts the model, and returns JAX-compatible action matrices.
```python
class Agent:
    def __init__(self, player: str, env_cfg) -> None:
        self.player = player
        self.opp_player = "player_1" if self.player == "player_0" else "player_0"
        self.env_cfg = env_cfg
        
        # Mapped directly to your GPU container network bridge:
        self.ollama_url = "http://192.168.1.200:11435" # Update to your model's host and port
        self.ollama_model = "llama3.2:3b" # Update to your model's name and version
        
        # Visual execution delay to keep console output readable in local simulations:
        self.tick_slowdown = 0.05  
        
        self.client = OllamaClient(host=self.ollama_url, model_name=self.ollama_model)
        
        self.system_prompt = (
            "You are Agent Zero. For each active unit listed, choose exactly one letter option "
            "from its available choices to score points or sap targets."
        )
        
        # Warmup Call: Avoids starting Step 0 cold (mitigates model-loading latency timeouts)
        self._warmup_model()

    def _warmup_model(self) -> None:
        # See Warmup Model
    def act(self, step: int, obs, remainingOverageTime: int = 60):
        # See Action Selection
```
**Warmup Model:**  
- Force our own silent pre-warmup call to pin the model weights into VRAM before Step 0. This avoids the 5-15 second delay when the model is first queried.
- Ollama will default to its own internal warmup if this step is skipped, but it will be slower and may cause timeouts in tournament environments.
```python
def _warmup_model(self) -> None:
        """
        Executes a silent pre-warmup call to pin model weights into VRAM before Step 0.
        When a model is first queried, loading its layers from SSD to GPU introduces a 
        5-15 second delay. This warmup call performs this step during agent startup.
        """
        try:
            print("[Agent Zero] Pre-warming VRAM allocation layers...", file=sys.stderr)
            warmup_payload = {
                "model": self.ollama_model,
                "prompt": "warmup",
                "stream": False,
                "keep_alive": "2h",
                "options": {"num_predict": 1}
            }
            req = urllib.request.Request(
                f"{self.ollama_url}/api/generate",
                data=json.dumps(warmup_payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST"
            )
            with urllib.request.urlopen(req, timeout=120) as response:
                response.read()
            print("[Agent Zero] Cold-start mitigated. Model loaded securely in VRAM.", file=sys.stderr)
        except Exception as e:
            print(f"[Agent Zero] Pre-warmup skipped: {e}", file=sys.stderr)
```

**Action Selection:**
- Lux AI S3 expects a JAX-compatible integer array of shape `(max_units, 3)` for each step.
- The `act` method translates the current board state into a textual menu, queries the LLM for decisions, and maps those decisions back to the required action format.
```python
def act(self, step: int, obs, remainingOverageTime: int = 60):
        """
        The core loop executed by the Lux AI environment at each simulation frame.
        """
        team_id = 0 if self.player == "player_0" else 1
        units_mask = obs["units_mask"][team_id]
        max_units = units_mask.shape[0]
        
        # Pre-allocate blank action matrix:
        # The environment expects an integer numpy array of shape (max_units, 3).
        # Matrix format per unit: [action_type, parameter_1/dx, parameter_2/dy]
        actions = np.zeros((max_units, 3), dtype=np.int32)
        
        # Identify currently active units (only control living units):
        active_units = []
        for idx, active in enumerate(units_mask):
            if active:
                active_units.append(f"unit_{idx}")
                
        # Early-exit optimization: If all our units are destroyed, immediately return wait states.
        if len(active_units) == 0:
            return actions
        
        # 1. Translate board states into textual multiple-choice menus:
        menu_state, legal_menus = StateExtractor.extract_menu(step, obs, self.player, self.env_cfg)
        
        # 2. Dynamically construct JSON schema to force-restrict output syntax:
        # Example schema output structure:
        # {
        #   "type": "object",
        #   "properties": {
        #       "unit_0": {"type": "string", "enum": ["A", "B", "C"]},
        #       "unit_1": {"type": "string", "enum": ["A", "B"]}
        #   },
        #   "required": ["unit_0", "unit_1"],
        #   "additionalProperties": false
        # }
        properties = {}
        for unit_id in active_units:
            unit_menu = legal_menus.get(unit_id, {})
            legal_letters = list(unit_menu.keys())
            properties[unit_id] = {
                "type": "string",
                "enum": legal_letters
            }
            
        response_schema = {
            "type": "object",
            "properties": properties,
            "required": active_units,
            "additionalProperties": False
        }
        
        # 3. Query the LLM brain to make decisions:
        decisions = self.client.query_model(self.system_prompt, menu_state, response_schema)
        
        # 4. Map text decisions directly back to verified JAX environment coordinates:
        for idx, active in enumerate(units_mask):
            if active:
                unit_id = f"unit_{idx}"
                # Safely parse the value; fall back to 'A' (WAIT) if the key is missing
                chosen_key = str(decisions.get(unit_id, "A")).upper().strip()
                unit_menu = legal_menus.get(unit_id, {})
                
                if chosen_key in unit_menu:
                    # Map the letter choice to its game action array (e.g., "B" -> [2, 0, 0])
                    actions[idx] = unit_menu[chosen_key]
                else:
                    # Secondary fallback to prevent illegal action crashes
                    actions[idx] = unit_menu.get("A", [0, 0, 0])
                    
        # Apply visual pace control to keep match logs readable:
        time.sleep(self.tick_slowdown)
        
        # Return the final JAX action array to the Lux environment loop
        return actions
```

---
### *REMINDER: Remember to save and backup your work! 💾*
---