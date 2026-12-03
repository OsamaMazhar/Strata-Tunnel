"""python3 test_calibrate_tunnel.py - checks the RAM budget math against pinned sizes logged by a Gyro-S run (48 layers x 512 experts)."""
import importlib.util, sys, types
sys.modules['tunnel_config'] = types.ModuleType('tunnel_config')
rc = types.ModuleType('resident_cluster'); rc.Cluster = rc.DUAL = None; sys.modules['resident_cluster'] = rc
spec = importlib.util.spec_from_file_location('cal', __file__.replace('test_calibrate_tunnel.py', 'calibrate-tunnel.py'))
cal = importlib.util.module_from_spec(spec); spec.loader.exec_module(cal)
base = {'cut': 24, 'head_experts': 6500, 'tail_experts': 3000, 'prefill_batch': 512, 'model': {'layers': 48, 'experts_per_layer': 512}}
c = cal.placed(base, {})
assert c['head_ram_gib'] == 6, c    # logged: 5788 experts, 5.66 GiB pinned -> 6 (whole GiB)
assert c['tail_ram_gib'] == 10, c    # logged: 9288 experts, 9.08 GiB pinned -> 10
c = cal.placed(base, {'cut': 25, 'head_experts': 6800})
assert c['cut'] == 25 and isinstance(c['tail_ram_gib'], int)
assert cal.default_plan(base)[0] == {}
print('ok')
