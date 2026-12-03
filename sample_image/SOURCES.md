# Sample images

`group.jpg`, `selfi.jpg` and `wild.jpg` are the original samples. The rest are real, flawed
photos (CC-licensed or public domain, from Wikimedia Commons and Flickr via Openverse) whose
composition a camera move can fix: tilted horizons (`roll_deg`), subjects cut off or crowded by
the frame edge (`shift_x/y`, `orbit_deg`), subjects too small (`zoom`, `distance`) and awkward
camera heights (`elevation_deg`). The prefix names the main flaw.

Run one: `CUDA_VISIBLE_DEVICES=4 bash pipeline.sh sample_image/tilt_seagull.jpg`

Licenses with NC allow non-commercial use only. BY and BY-SA require attribution (below).

| file | flaw (expected fix) | source | author | license |
|---|---|---|---|---|
| tilt_lake.jpg | roll: horizon slightly off level | [Bled-269228.jpg](https://commons.wikimedia.org/wiki/File:Bled-269228.jpg) | Alex Klopcic | CC0 |
| tilt_seagull.jpg | roll: sea horizon tilted | [seagull and crooked horizon](https://www.flickr.com/photos/81342178@N00/102699240) | jimw | CC BY 2.0 |
| tilt_boat_horizon.jpg | roll: strongly tilted shoreline, empty sky | [Crooked horizon](https://www.flickr.com/photos/7714612@N04/14146662835) | Teresa Trimm | CC BY-SA 2.0 |
| tilt_bikes.jpg | roll: tilted horizon behind cluttered subject | [Parked](https://www.flickr.com/photos/59692385@N00/34345215562) | cyclingshepherd | CC BY-NC-SA 2.0 |
| tilt_promenade.jpg | roll: ~20 deg tilt, beyond the +-10 deg range (clamp test) | [tattooed beach dude](https://www.flickr.com/photos/44124401641@N01/295735637) | istolethetv | CC BY 2.0 |
| tilt_tram.jpg | roll: Dutch-angle street, tram off center | [CCFL577@RConcªº&grafito.jpg](https://commons.wikimedia.org/wiki/File:CCFL577@RConc%C2%AA%C2%BA%26grafito.jpg) | Simon Doggett | CC BY 2.0 |
| tilt_cycleway.jpg | roll: tilted amateur snapshot, blown-out sky | [Ciclovia e Orla de Santos.jpg](https://commons.wikimedia.org/wiki/File:Ciclovia_e_Orla_de_Santos.jpg) | Genilson França | Public domain |
| tilt_house.jpg | roll: tilted facade, roof dominates the top | [ODC 4-25-11-Tilted horizon](https://www.flickr.com/photos/61271268@N02/5656557508) | Slatz12 | CC BY-SA 2.0 |
| tilt_night_tram.jpg | roll: tilted night street, stranger's head at bottom left | [20200206 Restauradores Glória 7662 (49658145058).jpg](https://commons.wikimedia.org/wiki/File:20200206_Restauradores_Gl%C3%B3ria_7662_(49658145058).jpg) | Ray Swi-hymn from Sijhih-Taipei, Taiwan | CC BY-SA 2.0 |
| cutoff_comic_fair.jpg | shift: face cut by right edge, tilted | [Braderie BD au Palais des Beaux-Arts de Lille.jpg](https://commons.wikimedia.org/wiki/File:Braderie_BD_au_Palais_des_Beaux-Arts_de_Lille.jpg) | La Voix du Nord | CC BY-SA 4.0 |
| cutoff_niagara.jpg | shift/orbit: face cut by left edge | [Tourist snapshot](https://www.flickr.com/photos/44124370018@N01/23481795890) | daveynin | CC BY 2.0 |
| intruder_hills.jpg | shift/zoom: head poking in at bottom right, empty sky | [Tilted Horizon](https://www.flickr.com/photos/41894169878@N01/3579117088) | notanyron | CC BY-NC-SA 2.0 |
| edge_bench_shipwreck.jpg | shift: bench cut off at bottom right | [75' humanitarian ship flips twice and crashes into Four Seasons Hualalai reef; one lost at sea.](https://www.flickr.com/photos/44124348109@N01/16001775028) | jurvetson | CC BY 2.0 |
| occluder_park.jpg | shift/elevation: photographer's head in the bottom of the frame (pre-cropped to 16:9 from the bottom, so the head survives the pipeline's centre crop) | [Kids Playing at the Park](https://www.flickr.com/photos/35925030@N05/6696462589) | thelesleyshow | CC BY 2.0 |
| group_yosemite.jpg | shift/zoom out: group cropped by the bottom edge, cramped | [Family Photo at Glacier Point](https://www.flickr.com/photos/59518841@N00/2682673256) | GraceFamily | CC BY 2.0 |
| small_cat.jpg | zoom/distance: subject tiny in empty pavement, shot from above | [White Cat on the Floor](https://www.flickr.com/photos/81969889@N00/2316934104) | Shlomi Fish | CC BY 2.0 |
| small_couple_door.jpg | zoom/distance: people tiny in the frame | [Cat and Friend at excellent restaurant.](https://www.flickr.com/photos/45776209@N00/6804249740) | VeniceVandal | CC BY-NC-SA 2.0 |
| foreground_parking_lot.jpg | elevation/shift: half the frame is empty asphalt | [Canyon Lodge, registration](https://www.flickr.com/photos/80223459@N05/9395582098) | YellowstoneNPS | CC PDM 1.0 |
| foreground_steps.jpg | elevation/zoom: steps fill the frame, kids tiny | [Kids Playing in the Park](https://www.flickr.com/photos/53301297@N00/9525352473) | pasa47 | CC BY 2.0 |
| highangle_cat.jpg | elevation/shift: looking down on the cat, trash bag in frame | [Ginger cat on the floor](https://www.flickr.com/photos/81969889@N00/2883069188) | Shlomi Fish | CC BY 2.0 |
| sideon_car.jpg | orbit: flat side-on view of a car | [electric car charging point](https://www.flickr.com/photos/53938557@N00/359123912) | frankh | CC BY 2.0 |
| clutter_pool_party.jpg | shift/elevation: trash bin in foreground, people cut at right | [White Trash Party](https://www.flickr.com/photos/37718677955@N01/153897743) | clickykbd | CC BY-NC-SA 2.0 |
| highangle_dinner.jpg | elevation/shift: high angle over table, diner cut at left | [Friends in a restaurant](https://www.flickr.com/photos/59887071@N08/5470663737) | lunareffect | CC BY-SA 2.0 |
| cat_office.jpg | elevation/orbit: cluttered background, tail cut off | [maine coon cat on the floor](https://www.flickr.com/photos/138952030@N06/24055494697) | zzorna | CC CC0 1.0 |
