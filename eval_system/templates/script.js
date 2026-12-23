const elements = {
    statusDot: document.getElementById('connection-status'),
    imgUav: document.getElementById('img-uav'),
    imgUgv: document.getElementById('img-ugv'),
    itemId: document.getElementById('item-id'),
    questionText: document.getElementById('question-text'),
    optionsList: document.getElementById('options-list'),
};

let currentItem = null;

async function fetchQuestion(nav = null) {
    try {
        let url = '/api/state?_=' + Date.now();
        if (nav) {
            url += '&nav=' + nav;
        }
        const response = await fetch(url, { cache: "no-store" });
        if (!response.ok) throw new Error('Network response was not ok');
        const data = await response.json();

        if (data.status === 'completed') {
            currentItem = null;
            elements.statusDot.classList.remove('connected');
            elements.statusDot.style.color = 'var(--success)';

            if (data.progress) {
                updateProgress(data.progress);
            }
            return;
        }

        elements.statusDot.classList.add('connected');
        renderQuestion(data.item);
        updateProgress(data.progress);

    } catch (error) {
        console.error('Failed to fetch question:', error);
        elements.statusDot.classList.remove('connected');
        elements.statusDot.style.color = 'var(--danger)';
    }
}

function renderQuestion(item) {
    currentItem = item;

    elements.itemId.textContent = item.question_id;
    elements.questionText.textContent = item.question;

    elements.imgUav.src = item.uav_image;
    elements.imgUgv.src = item.ugv_image;

    elements.optionsList.replaceChildren();
    const letters = ['A', 'B', 'C', 'D'];

    letters.forEach(letter => {
        const text = item.options[letter];
        if (!text) return;

        const btn = document.createElement('div');
        btn.className = 'option-btn';
        btn.dataset.letter = letter;

        const optionLetter = document.createElement('span');
        optionLetter.className = 'option-letter';
        optionLetter.textContent = letter + '.';
        const optionText = document.createElement('span');
        optionText.className = 'option-text';
        optionText.textContent = text.replace(/^[A-D][.)]\s*/, '');
        btn.append(optionLetter, optionText);

        if (item.selected_answer === letter) {
            btn.classList.add('selected');
        }

        btn.onclick = () => submitOption(letter);
        elements.optionsList.appendChild(btn);
    });
}

async function submitOption(letter) {
    if (!currentItem) return;

    document.querySelectorAll('.option-btn').forEach(btn => {
        btn.style.pointerEvents = 'none';
        btn.style.opacity = '0.7';
        if (btn.dataset.letter === letter) {
            btn.classList.add('selected');
        }
    });

    const payload = {
        question_id: currentItem.question_id,
        answer: letter
    };

    try {
        const response = await fetch('/api/submit', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify(payload)
        });

        if (!response.ok) throw new Error('Submit failed');

        document.querySelectorAll('.option-btn').forEach(btn => {
            btn.style.pointerEvents = 'auto';
            btn.style.opacity = '1';
        });

    } catch (error) {
        console.error('Failed to submit answer:', error);
        alert('Failed to submit answer. Check terminal logs.');
        document.querySelectorAll('.option-btn').forEach(btn => {
            btn.style.pointerEvents = 'auto';
            btn.style.opacity = '1';
            btn.classList.remove('selected');
        });
    }
}

function updateProgress(progress) {
    if (!progress) return;

    document.getElementById('count-answered').textContent = progress.answered;
    document.getElementById('count-remaining').textContent = progress.total - progress.answered;
}

document.addEventListener('keydown', (e) => {
    if (e.key === 'ArrowLeft') {
        fetchQuestion('prev');
    } else if (e.key === 'ArrowRight') {
        fetchQuestion('next');
    }
    else if (['a', 'b', 'c', 'd', 'A', 'B', 'C', 'D'].includes(e.key)) {
        if (currentItem) submitOption(e.key.toUpperCase());
    } else if (['1', '2', '3', '4'].includes(e.key)) {
        if (currentItem) {
            const map = {'1': 'A', '2': 'B', '3': 'C', '4': 'D'};
            submitOption(map[e.key]);
        }
    }
});

window.addEventListener('DOMContentLoaded', () => {
    fetchQuestion();
});
