import os
import sys
import json
import time
import urllib.request
import urllib.error
import numpy as np

# Ensure correct relative imports in Lux kit environment
sys.path.append(os.path.dirname(__file__))

class StateExtractor:
    """
    StateExtractor translates raw numerical Lux AI Season 3 game states 
    into a highly dense, menu-driven set of multiple-choice legal actions
    to minimize GPU prompt evaluation latency and math overhead.
    """
    @staticmethod
    def extract_menu(step: int, obs, player_id: str, env_cfg) -> tuple[str, dict]:
        try:
            opp_id = "player_1" if player_id == "player_0" else "player_0"
            team_id = 0 if player_id == "player_0" else 1
            opp_team_id = 1 if team_id == 0 else 0
            
            # Match Metrics
            team_points = int(obs["team_points"][team_id])
            opp_points = int(obs["team_points"][opp_team_id])
            team_wins = int(obs["team_wins"][team_id])
            opp_wins = int(obs["team_wins"][opp_team_id])
            
            # Map Dimensions
            map_h, map_w = 24, 24
            if "map_features" in obs:
                for key, val in obs["map_features"].items():
                    if hasattr(val, "shape") and len(val.shape) == 2:
                        map_h, map_w = val.shape
                        break
            
            # Parse relics (points of interest)
            relics = []
            if "relic_nodes" in obs:
                r_positions = obs["relic_nodes"]
                r_mask = obs["relic_nodes_mask"]
                for r_idx in range(len(r_mask)):
                    if r_mask[r_idx]:
                        relics.append({
                            "id": f"relic_{r_idx}",
                            "x": int(r_positions[r_idx][0]),
                            "y": int(r_positions[r_idx][1])
                        })
            
            # Parse enemy coordinates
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
            
            # Generate multiple-choice menu for our active ships
            lines = [
                f"# CHESS REPORT - STEP {step}",
                f"Score: US {team_points} (Wins:{team_wins}) | THEM {opp_points} (Wins:{opp_wins})",
                ""
            ]
            
            legal_menus = {}  # Store legal translation mappings for post-parsing
            
            for u_idx in range(len(units_mask[team_id])):
                if units_mask[team_id][u_idx]:
                    unit_id = f"unit_{u_idx}"
                    u_x = int(unit_positions[team_id][u_idx][0])
                    u_y = int(unit_positions[team_id][u_idx][1])
                    u_energy = int(unit_energies[team_id][u_idx])
                    
                    lines.append(f"## {unit_id.upper()}")
                    lines.append(f"Location: [{u_x},{u_y}] | Energy: {u_energy}/400")
                    
                    # Highlight target relationships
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
                    option_char_code = ord('A')
                    
                    # 1. Option A: WAIT (Cost: 0 energy)
                    char = chr(option_char_code)
                    lines.append(f"  - {char}: WAIT (Stay at [{u_x},{u_y}])")
                    unit_menu[char] = [0, 0, 0]
                    option_char_code += 1
                    
                    # 2. Options B-E: Moves (Cost: 20 energy)
                    if u_energy >= 20:
                        directions = [
                            ("UP", 1, 0, -1),
                            ("RIGHT", 2, 1, 0),
                            ("DOWN", 3, 0, 1),
                            ("LEFT", 4, -1, 0)
                        ]
                        for label, code, dx, dy in directions:
                            nx, ny = u_x + dx, u_y + dy
                            if 0 <= nx < map_w and 0 <= ny < map_h:
                                char = chr(option_char_code)
                                # Contextual cueing for where the move leads
                                context_str = ""
                                for relic in relics:
                                    old_dist = abs(u_x - relic["x"]) + abs(u_y - relic["y"])
                                    new_dist = abs(nx - relic["x"]) + abs(ny - relic["y"])
                                    if new_dist < old_dist:
                                        context_str = f" (closer to {relic['id']})"
                                        break
                                
                                lines.append(f"  - {char}: Move {label} to [{nx},{ny}]{context_str}")
                                unit_menu[char] = [code, 0, 0]
                                option_char_code += 1
                    
                    # 3. Options F+: Saps (Cost: 0 energy)
                    for enemy in enemies:
                        ex, ey = enemy["x"], enemy["y"]
                        dx, dy = ex - u_x, ey - u_y
                        if abs(dx) <= 2 and abs(dy) <= 2:
                            char = chr(option_char_code)
                            lines.append(f"  - {char}: SAP {enemy['id']} at [{ex},{ey}] (reduces enemy energy)")
                            unit_menu[char] = [0, dx, dy]
                            option_char_code += 1
                    
                    lines.append("")
                    legal_menus[unit_id] = unit_menu
            
            return "\n".join(lines), legal_menus

        except Exception as e:
            print(f"[StateExtractor Error] {e}", file=sys.stderr)
            raise e


class OllamaClient:
    """
    Inference interface designed to maximize local GPU utilization for Gemma 1B.
    Utilizes strict JSON response schemas to force the 1B parameters to remain compliant.
    """
    def __init__(self, host: str = "http://localhost:11434", model_name: str = "gemma3:1b") -> None:
        self.host = host.rstrip('/')
        self.model_name = model_name

    def query_model(self, system_prompt: str, user_prompt: str, response_schema: dict = None) -> dict:
        url = f"{self.host}/api/generate"
        
        payload = {
            "model": self.model_name,
            "prompt": f"{system_prompt}\n\n### CHESS REPORT:\n{user_prompt}",
            "stream": False,
            "format": response_schema if response_schema else "json",
            "keep_alive": "2h",
            "options": {
                "temperature": 0.1,       # Drop temperature close to 0 to prevent creative letter hallucinations
                "num_ctx": 2048,          # Dense context allocation
                "num_predict": 128        # Gemma 1B responds instantly when predictions are restricted
            }
        }
        
        data_bytes = json.dumps(payload).encode("utf-8")
        retries = 3
        backoff = 1.0
        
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
            except Exception as e:
                print(f"[Ollama Error] General query failure: {e}", file=sys.stderr)
                return {}
        return {}


class Agent:
    """
    Main Agent orchestrator executing the LLM observation loops and processing pipelines.
    """
    def __init__(self, player: str, env_cfg) -> None:
        self.player = player
        self.opp_player = "player_1" if self.player == "player_0" else "player_0"
        self.env_cfg = env_cfg
        
        # Mapped to port 11437 for your dedicated gemma1b container
        self.ollama_url = "http://192.168.50.220:11437"
        self.ollama_model = "gemma3:1b"
        
        self.tick_slowdown = 0.05  
        
        self.client = OllamaClient(host=self.ollama_url, model_name=self.ollama_model)
        
        self.system_prompt = (
            "You are Agent Zero, a master tactical AI commanding space harvesters.\n"
            "Choose exactly one letter option from the available choices for each active unit to score points."
        )
        
        # Execute silent pre-warmup call to pin weights in VRAM before Step 0 begins
        self._warmup_model()

    def _warmup_model(self) -> None:
        try:
            print("[Agent Zero] Pre-warming RTX 2060 VRAM allocation layers...", file=sys.stderr)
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

    def act(self, step: int, obs, remainingOverageTime: int = 60):
        team_id = 0 if self.player == "player_0" else 1
        units_mask = obs["units_mask"][team_id]
        max_units = units_mask.shape[0]
        
        # Pre-allocate blank JAX output array
        actions = np.zeros((max_units, 3), dtype=np.int32)
        
        # Identify currently active unit keys
        active_units = []
        for idx, active in enumerate(units_mask):
            if active:
                active_units.append(f"unit_{idx}")
                
        # Early-exit if there are no surviving units to manage
        if len(active_units) == 0:
            return actions
        
        # 1. Translate observations into simplified multiple-choice menus
        menu_state, legal_menus = StateExtractor.extract_menu(step, obs, self.player, self.env_cfg)
        
        # 2. Dynamically construct JSON schema to force-restrict output syntax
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
        
        # 3. Query Gemma 1B under strict schema constraints (instantaneous execution)
        decisions = self.client.query_model(self.system_prompt, menu_state, response_schema)
        
        # 4. Map decisions directly to verified JAX action arrays
        for idx, active in enumerate(units_mask):
            if active:
                unit_id = f"unit_{idx}"
                
                # ACCOMMODATION: Explicitly sanitise lowercase character responses generated by Gemma
                chosen_key = str(decisions.get(unit_id, "A")).upper().strip()
                unit_menu = legal_menus.get(unit_id, {})
                
                if chosen_key in unit_menu:
                    actions[idx] = unit_menu[chosen_key]
                else:
                    # Fallback safely to WAIT (Option A) if any unmapped keys slip through
                    actions[idx] = unit_menu.get("A", [0, 0, 0])
                    
        # Apply clean visual pace control
        time.sleep(self.tick_slowdown)
        return actions

# ==============================================================================
# REMINDER: Please remember to save and backup your code work! 💾
# ==============================================================================