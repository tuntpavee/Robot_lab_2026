# Gemini analysis results (gemini-3-flash-preview)

## bus: YOLO says **person** (0.92)

| Colour crop | Mask |
|---|---|
| <img src="crops/bus_crop.jpg" height="160"> | <img src="crops/bus_mask.png" height="160"> |

The object is a person standing outdoors with arms crossed, wearing a textured, cream-colored fleece coat, blue jeans, and tan sneakers. 

The segmentation mask is partially accurate but incomplete. It captures the main torso and legs well; however, it fails to include the top of the person's head and hair. There is also minor clipping at the very bottom of the shoes.

The classification of the object as a 'person' is correct.

---

## dog: YOLO says **dog** (0.48)

| Colour crop | Mask |
|---|---|
| <img src="crops/dog_crop.jpg" height="160"> | <img src="crops/dog_mask.png" height="160"> |

The object is a dog with dense, curly, light-brown fur, likely a poodle or similar breed. It is curled up in a resting position atop a pile of footwear, including red flip-flops and white sneakers. The segmentation mask is highly accurate, precisely following the textured silhouette of the animal's curly fur and covering the visible body mass effectively. The classification of the object as a 'dog' is correct.

---

## elephant: YOLO says **elephant** (0.58)

| Colour crop | Mask |
|---|---|
| <img src="crops/elephant_crop.jpg" height="160"> | <img src="crops/elephant_mask.png" height="160"> |

The object is a live elephant, partially obscured by dense foliage and seen from the rear. It appears to be carrying a howdah or equipment on its back. The classification of 'elephant' is **correct**, as evidenced by the characteristic grey, wrinkled skin texture and anatomical shape.

The segmentation mask is only moderately accurate. While it captures the main visible bulk of the body, it **misses** the equipment on the back and the tail extending to the right. Additionally, the bottom edge of the mask incorrectly includes some of the surrounding foliage. Overall, the mask identifies the primary mass but fails to cover significant peripheral details.

---

## food_bowls: YOLO says **broccoli** (0.79)

| Colour crop | Mask |
|---|---|
| <img src="crops/food_bowls_crop.jpg" height="160"> | <img src="crops/food_bowls_mask.png" height="160"> |

The object consists of fresh, cooked broccoli florets with a vibrant green color and a moist, glistening texture. 

The segmentation mask accurately follows the contours of the primary cluster of broccoli. However, it is incomplete as it misses the smaller, separate piece of broccoli floret visible at the bottom left of the image. 

The classification of the object as 'broccoli' is correct.

---

## giraffes: YOLO says **giraffe** (0.94)

| Colour crop | Mask |
|---|---|
| <img src="crops/giraffes_crop.jpg" height="160"> | <img src="crops/giraffes_mask.png" height="160"> |

The giraffe is standing in an outdoor enclosure, exhibiting a healthy, distinct reticulated pattern. Its posture is upright, with its neck angled upward and toward the left.

The classification of 'giraffe' is correct. However, the segmentation mask is only partially accurate. While it covers the main torso and neck, it incorrectly includes a horizontal tree branch in the background to the right of the neck. Additionally, the mask lacks detail on the legs, merging them into blocky shapes, and fails to precisely capture the thin tail, instead producing a blunt protrusion. Overall, it misses the finer extremities and incorporates environmental clutter.

---

## horses: YOLO says **horse** (0.69)

| Colour crop | Mask |
|---|---|
| <img src="crops/horses_crop.jpg" height="160"> | <img src="crops/horses_mask.png" height="160"> |

The object is a white horse in a dynamic, rearing position during a performance. It is equipped with a saddle and is being handled by a rider. The classification as a 'horse' is correct.

The segmentation mask accurately identifies the general silhouette but lacks precision. It incorrectly merges the rider and saddle into the horse’s mask, treating them as a single entity. Furthermore, the mask is coarse, missing the definition of the front legs and the fine texture of the mane and tail. While the overall posture is captured, the inclusion of the rider makes the segmentation technically inaccurate for the specific 'horse' class.

---

## umbrella: YOLO says **person** (0.95)

| Colour crop | Mask |
|---|---|
| <img src="crops/umbrella_crop.jpg" height="160"> | <img src="crops/umbrella_mask.png" height="160"> |

The object is a person (a woman) in good condition, smiling and holding a pink umbrella while wearing a floral swimsuit. The classification as 'person' is correct.

The segmentation mask accurately captures the woman's head, torso, and arms. However, it is incomplete as it misses the umbrella she is holding and the handle visible in her hand. Additionally, the mask slightly clips the bottom right edge of her arm. While the primary human figure is well-defined, the exclusion of the handheld accessory makes the mask technically incomplete for the full scene involving the person.

---

## vase: YOLO says **vase** (0.89)

| Colour crop | Mask |
|---|---|
| <img src="crops/vase_crop.jpg" height="160"> | <img src="crops/vase_mask.png" height="160"> |

The object is a white, fluted, pedestal-style container in excellent condition, currently holding a dense arrangement of flowers. 

The segmentation mask accurately identifies the main body and base of the object. however, it is slightly incomplete at the top; the mask follows the irregular boundary of the flowers rather than the actual rim of the container, missing the upper edges of the vessel.

The class 'vase' is correct, as the object is serving as a floral container. More specifically, it can be described as a garden urn or planter, but 'vase' remains a valid functional classification.

---

## zebra: YOLO says **zebra** (0.95)

| Colour crop | Mask |
|---|---|
| <img src="crops/zebra_crop.jpg" height="160"> | <img src="crops/zebra_mask.png" height="160"> |

The object is a healthy zebra shown grazing in a grassy environment. Its characteristic fine black and white stripe pattern, typical of a Grevy's zebra, is clearly visible. 

The classification of 'zebra' is correct. 

The segmentation mask accurately covers the main body, head, and visible front legs within the crop. However, it is slightly imprecise as it misses the finer details and protrusions of the mane along the neck and back, smoothing over those textured areas. Despite this minor exclusion of the hair, the mask accurately reflects the overall silhouette of the animal.

---

