# Badminton Detector | Two-speaker script

Hand over after slide 8. Aim to finish by 4:45. Block quotes are rehearsal cues.

## Speaker A

### 01 · Badminton Detector · 0:00–0:14

> Open with the question. Keep the introduction brief.

We’re Team Thirteen. Imagine trying to find every smash by one player in a doubles match. Could a computer do that for us? We built Badminton Detector to find out.

### 02 · Four players, one shuttle · 0:14–0:36

> Click the video in Slide Show mode. Speak over the silent replay.

Follow the yellow trail. B1 lifts the shuttle and A2 jumps for a smash. The system gets the smash and the player right. But watch the first shot. It recognizes the lift and credits A1, a player on the wrong team.

### 03 · Who hit the shuttle, and when? · 0:36–0:52

> Point to the player IDs and the shuttle trail.

YOLO locates the players’ joints, and TrackNet follows the shuttle. A separate neural network compares wrist positions and changes in shuttle speed to estimate who made contact and when.

### 04 · How did the defenders change position? · 0:52–1:08

> Follow the two blue dots from left to right.

We use the four court corners to map each player’s feet onto a court diagram. The blue pair starts front and back. By the smash, they’re defending side by side.

### 05 · Why split the data by match? · 1:08–1:27

> Explain why complete matches stay together.

To classify strokes, we used over twenty-seven thousand examples from thirty-seven singles matches. We kept each match in one split so that similar frames from the same rally could never appear in both training and testing.

### 06 · Net shots outnumber serves by 4.5 to 1 · 1:27–1:43

> Compare the first and last bars.

We grouped eighteen stroke types into six classes. The training set had over four times as many net shots as serves. We gave errors on rarer classes more weight during training.

### 07 · What changes around contact? · 1:43–2:03

> Point to preparation, contact and follow-through in order.

A raised racket could lead to a smash or a drop. We give a Transformer eleven samples around contact. Self-attention lets it compare different moments, like the player’s swing and the direction the shuttle takes afterward.

### 08 · Why keep the model from epoch 11? · 2:03–2:23

> Hand over to Speaker B, who advances to slide 9.

We chose the model using validation data. We averaged F1 across six classes so each one counted equally. The best score came in the eleventh of fourteen training rounds. Now my teammate will show you the test results.

## Speaker B

### 09 · Combining both inputs worked best · 2:23–2:46

> Compare all three bars. Specify the test conditions.

We ran an ablation study by training three models with different inputs. Shuttle motion alone beat pose alone. Combining both worked best, reaching eighty-five point six percent accuracy. That result is for singles, with the contact time and court side already known.

### 10 · Drives and pushes were hardest to classify · 2:46–3:02

> Compare the highest and lowest F1 scores.

Serves were easiest to recognize. Drives and pushes were hardest. Out of more than eight hundred drives and pushes, the model mistook almost three hundred for clears, lifts or net shots.

### 11 · Can recent strokes predict the next one? · 3:02–3:21

> Compare the first choices in the Top 1 column.

Can we predict the next shot? Always guessing the most common stroke worked about thirty-six percent of the time. Counting what usually followed the last one or two strokes raised that to about half. This assumes correct previous labels.

### 12 · Where did the doubles errors occur? · 3:21–3:48

> Read down the left table. The right side shows a separate test.

For doubles, we checked fourteen hits from four clips of one match. AI helped label them, without independent review. For eleven hits the timing matched. Ten also had the right player, and six had the right stroke too. When we supplied the time and hitter, it classified eight strokes correctly. The tracking coordinates could still be wrong.

### 13 · How much does tracking noise matter? · 3:48–4:07

> Compare the first two rows. The classifier stays fixed.

To test sensitivity to tracking errors, we kept the classifier fixed and added noise only to the shuttle coordinates in singles. Macro F1 fell from zero point eight four to zero point eight zero. Tracking quality matters.

### 14 · Two mistakes in the same match · 4:07–4:25

> Point to the lift first, then the push.

On the left, the model picked the wrong hitter. On the right, it found A1 but called a push a net shot. Even with the correct time and player, that error remained. We still need to check the tracks.

### 15 · What can we trust in doubles? · 4:25–4:45

> Close with the practical use. Leave 15 seconds in reserve.

Doubles brings more players, more chances for occlusion and a potentially different mix of shots. That’s domain shift. For now, we’d use Badminton Detector to find shots worth reviewing. Next, we’ll ask two reviewers to label more doubles matches and test on new matches. Thank you.
