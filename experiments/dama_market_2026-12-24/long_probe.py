"""Three synthetic sessions, 12 QA pairs. The requested fact occurs only once."""
def sessions(Session, Turn):
    topics = [
        ("My dog is named Pepper and loves hiking.", "Which trails do you take?"),
        ("We hike the lake trail on Sundays.", "That sounds like a good routine."),
        ("I bought a red leash last week.", "A bright leash should be easy to spot."),
        ("I pack water and a folding bowl.", "That should help on long walks."),
        ("I started a photography course.", "What do you photograph?"),
        ("Mostly buildings in the old town.", "Try photographing the details around doorways."),
        ("I use a secondhand camera.", "What lens came with it?"),
        ("It came with a fifty millimeter lens.", "That is a versatile focal length."),
        ("I started cooking more at home.", "Which dishes do you enjoy?"),
        ("I make lentil soup every Tuesday.", "Do you add any herbs?"),
        ("I like fresh parsley in my soup.", "You could grow some in a pot."),
        ("My kitchen window gets morning sun.", "That could work for herbs."),
    ]
    return [Session(f"s{k}",f"{1+k} May 2023",
                    [Turn(role,text,str(2*i+j)) for i in range(4*k,4*k+4)
                     for j,(role,text) in enumerate(zip(("user","assistant"),topics[i]))])
            for k in range(3)]
