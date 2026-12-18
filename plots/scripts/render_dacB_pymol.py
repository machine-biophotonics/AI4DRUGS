from pathlib import Path

from pymol import cmd

ROOT = Path("/media/student/Data_HDD_12-TB/AI4DRUGS")
STRUCTURE = ROOT / "conglude" / "data" / "alphafold_biolip" / "AF-P24228.pdb"
OUTPUT = ROOT / "plots" / "plots" / "alphafold_dacB_P24228_plddt.png"
OUTPUT.parent.mkdir(parents=True, exist_ok=True)

cmd.reinitialize()
cmd.load(str(STRUCTURE), "dacB")
cmd.hide("everything", "all")
cmd.show("cartoon", "dacB")
cmd.set("cartoon_smooth_loops", 1)
cmd.set("cartoon_loop_radius", 0.15)
cmd.set("antialias", 2)
cmd.set("ray_shadows", 0)
cmd.set("ray_opaque_background", 1)
cmd.bg_color("white")

cmd.set_color("af_very_high", [0.000, 0.325, 0.839])
cmd.set_color("af_confident", [0.396, 0.796, 0.953])
cmd.set_color("af_low", [1.000, 0.859, 0.075])
cmd.set_color("af_very_low", [1.000, 0.490, 0.271])

cmd.color("af_very_low", "dacB")
cmd.color("af_low", "dacB and b > 50")
cmd.color("af_confident", "dacB and b > 70")
cmd.color("af_very_high", "dacB and b > 90")

cmd.orient("dacB")
cmd.zoom("dacB", 2.5)
cmd.ray(2000, 1500)
cmd.png(str(OUTPUT), width=2000, height=1500, dpi=300)
cmd.quit()
