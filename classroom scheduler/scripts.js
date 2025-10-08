document.addEventListener("DOMContentLoaded", function () {
    showClasses(); // Call showClasses when the DOM content is loaded

    const titleInput = document.querySelector("#title");
    const teacherInput = document.querySelector("#note-text");
    const scheduleButton = document.querySelector(".note-btn");

    scheduleButton.addEventListener("click", function (e) {
        e.preventDefault(); // Prevent default form submission
        scheduleClass();
    });

    function scheduleClass() {
        let classes = localStorage.getItem("classes") || "[]"; // Use an empty array if classes are not found
        let classesArray = JSON.parse(classes);

        let classObj = {
            title: titleInput.value,
            teacher: teacherInput.value
        };

        classesArray.push(classObj);
        localStorage.setItem("classes", JSON.stringify(classesArray));
        teacherInput.value = '';
        titleInput.value = '';
        showClasses();
    }

    function showClasses() {
        let classes = localStorage.getItem("classes") || "[]"; // Use an empty array if classes are not found
        let classesArray = JSON.parse(classes);
        let classesContainer = document.getElementById("classes-container");
        let html = '';

        if (classesArray.length === 0) {
            classesContainer.innerHTML = `Nothing to show! Please click on "Schedule Batch" button to add a new class.`;
            classesContainer.style.color = "gray";
            classesContainer.style.paddingTop = "10px";
            classesContainer.style.fontSize = "15px";
        } else {
            classesArray.forEach(function (element, index) {
                html += `
                    <div class="class-card">
                        <h2>${element.title}</h2>
                        <p>Teacher: ${element.teacher}</p>
                        <button onclick="deleteClass(${index})" class="deleteBtn">Delete Class</button>
                    </div>`;
            });
            classesContainer.innerHTML = html;
        }
    }

    function deleteClass(index) {
        let classes = localStorage.getItem("classes") || "[]"; // Use an empty array if classes are not found
        let classesArray = JSON.parse(classes);
        classesArray.splice(index, 1);
        localStorage.setItem("classes", JSON.stringify(classesArray));
        showClasses();
    }

    let searchBar = document.getElementById("searchTxt");
    searchBar.addEventListener("input", function () {
        let inputVal = searchBar.value.toLowerCase();
        let classCards = document.getElementsByClassName("class-card");

        Array.from(classCards).forEach(function (element) {
            let classTitle = element.getElementsByTagName('h2')[0].innerHTML.toLowerCase();
            if (classTitle.includes(inputVal)) {
                element.style.display = "block";
            } else {
                element.style.display = "none";
            }
        });
    });

    // Toggle submenu display
    function toggleSubmenu(submenuId) {
        var submenu = document.getElementById(submenuId);
        if (submenu.style.display === "block") {
            submenu.style.display = "none";
        } else {
            submenu.style.display = "block";
        }
    }

    document.getElementById("home-link").addEventListener("click", function (event) {
        event.preventDefault();
        toggleSubmenu("home-submenu");
    });

    document.getElementById("schedule-link").addEventListener("click", function (event) {
        event.preventDefault();
        toggleSubmenu("schedule-submenu");
    });

    document.getElementById("teachers-link").addEventListener("click", function (event) {
        event.preventDefault();
        toggleSubmenu("teachers-submenu");
    });

    document.getElementById("courses-link").addEventListener("click", function (event) {
        event.preventDefault();
        toggleSubmenu("courses-submenu");
    });
});

// Ensure this function is called after DOM content is loaded
showNotes();
const title = document.querySelector("#title");
const textArea = document.querySelector("#note-text");
const button = document.querySelector(".note-btn");

button.addEventListener("click", function (e) {
    let notes = localStorage.getItem("notes");
    if (notes == null) {
        notesObj = [];
    } else {
        notesObj = JSON.parse(notes);
    }

    let myObj = {
        title: title.value,
        textArea: textArea.value
    };

    notesObj.push(myObj);
    localStorage.setItem("notes", JSON.stringify(notesObj));
    textArea.value = '';
    title.value = '';
    showNotes();
});

function showNotes() {
    let notes = localStorage.getItem("notes");
    if (notes == null) {
        notesObj = [];
    } else {
        notesObj = JSON.parse(notes);
    }

    let html = '';
    notesObj.forEach(function (element, index) {
        html += `
        <div>
        <div class="card">
            <h2>${element.textArea}</h2>
            <p>${element.title}</p>
            <button onClick="deleteNote(${index})" class="deleteBtn">Delete Note</button>
        </div>
        </div>`;
    });

    let insertNotes = document.getElementById("notes");
    if (notesObj.length == 0) {
        insertNotes.innerHTML = `Nothing to show! Please click on "Schedule Batch" button to add a new class.`;
        insertNotes.style.color = "gray";
        insertNotes.style.paddingTop = "10px";
        insertNotes.style.fontSize = "15px";
    } else {
        insertNotes.innerHTML = html;
    }
}

function deleteNote(index) {
    let notes = localStorage.getItem("notes");
    if (notes == null) {
        notesObj = [];
    } else {
        notesObj = JSON.parse(notes);
    }
    notesObj.splice(index, 1);
    localStorage.setItem("notes", JSON.stringify(notesObj));
    showNotes();
}

let searchTxt = document.getElementById("searchTxt");
searchTxt.addEventListener("input", function () {
    let inputVal = searchTxt.value;
    console.log("input event fired", inputVal);
    let cards = document.getElementsByClassName("card");
    Array.from(cards).forEach(function (element) {
        let cardTxt = element.getElementsByTagName('h2')[0].innerHTML;
        if (cardTxt.includes(inputVal)) {
            element.style.display = "block";
        } else {
            element.style.display = "none";
        }
    });
});
