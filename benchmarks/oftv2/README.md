# OFTv2 on MOSS Image Base · the backpack case

Can the model learn a particular backpack and still draw an ordinary one? The adapter learned the green body, tan flap and diamond patch. It also put them on bags when the prompt omitted the trigger.

[Results and limitations](RESULTS.md) · [Selection and measurements](METHODOLOGY.md) · [Reproduction](REPRODUCE.md) · [Tile provenance](manifest.json)

![Four matched rows show the triggered bag, a generic backpack, a stylized render and a watercolor landscape. Columns show base and P_full at epochs 2, 4 and 8.](evidence/progression.webp)

Read across each row at seed 42. The second row is the critical control. Open the [full sheet](evidence/progression.webp) for labels and the [detail sheet](evidence/detail.webp) for native-scale fabric and buckle crops. These are generated examples. The training photos, original outputs and model weights are outside this public collection.
